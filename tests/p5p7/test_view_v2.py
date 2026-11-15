"""Tests for View V2 builder, method adapters and loaders (P5/7 §3 row 2).

Synthetic units through the real canonical builder, a deterministic fake
encoder for shape/index/mask/membership checks, and the pinned real MiniLM
(skipped when the offline snapshot is absent) for the 512-token accounting.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2 import canonical as C  # noqa: E402
from mhguard.view_v2 import loaders as L  # noqa: E402
from mhguard.view_v2.encoder_minilm512 import (CacheMismatchError, EncoderSpec, MiniLM512Encoder,  # noqa: E402
                                               PINNED_REVISION, SourceEmbeddingCache, sha256_text)
from mhguard.view_v2.view_builder import AgentRoundGraphViewBuilderV2, Ragged  # noqa: E402

from .fixtures import A, B, Cc, DEFAULT_SCRIPT, FAKE_SPEC, RICH_SCRIPT, ROLES, SWAP_SCRIPT, T, FakeEncoder, make_unit  # noqa: E402

def build_views(tmp_path, script, name="UNIT"):
    u = make_unit(tmp_path / ("raw_" + name), name=name, script=script)
    ep = C.build_canonical_episode(u, expected_actors=3)
    cdir = tmp_path / ("canon_" + name) / name
    C.write_canonical_episode(ep, cdir)
    cache = SourceEmbeddingCache(tmp_path / ("cache_" + name), FAKE_SPEC)
    builder = AgentRoundGraphViewBuilderV2(cache, FakeEncoder())
    builder.ensure_encoded(cdir)
    views = builder.build_episode(cdir)
    src = {s.source_utterance_id: s.source_index for s in ep.sources}
    return ep, views, src


def test_view_is_a_causal_prefix_with_bound_embeddings(tmp_path):
    ep, views, src = build_views(tmp_path, DEFAULT_SCRIPT)
    v1, v2 = views
    assert (v1.n_sources, len(v1.delivery_ids), len(v1.session_ids), int(v1.session_turn_index.numel())) == (2, 3, 2, 3)
    assert (v2.n_sources, len(v2.delivery_ids), len(v2.session_ids), int(v2.session_turn_index.numel())) == (4, 5, 3, 5)
    assert v1.source_ids == ("U1", "U2") and v2.source_ids == ("U1", "U2", "U3", "U4")
    assert int(v1.arc_index_src_dst.shape[1]) == 3 and int(v2.arc_index_src_dst.shape[1]) == 3
    for i, sid in enumerate(v2.source_ids):
        np.testing.assert_allclose(v2.source_embedding_raw[i].numpy(), FakeEncoder.vec(T[sid]), rtol=0, atol=0)
    assert torch.allclose(v2.source_embedding_unit.norm(dim=1), torch.ones(4), atol=1e-6)
    assert v2.source_generation_id == ("gU1", "gU2", "gU3", "gU4")
    assert v1.actor_scorable_mask.tolist() == [True, True, False] and v1.actor_present_mask.tolist() == [True, True, True]
    assert v2.actor_present_mask.tolist() == [True, True, False]
    assert v2.actor_public_role_index.tolist() == [C.ROLE_VOCABULARY.index(ROLES[a]) for a in (A, B, Cc)]
    assert v2.actor_history_source_indices.bags() == [[src["U1"], src["U4"]], [src["U2"], src["U3"]], []]
    assert v2.opened_session_partner_offsets.tolist() == [0, 2, 3, 3]
    assert v2.opened_session_partner_checkpoint.tolist() == [1, 1, 2] and v2.opened_session_partner_target.tolist() == [1, 2, 0]
    assert v2.reply_to_delivery_index.tolist() == [-1, 0, -1, -1, 3]
    assert v1.opportunity_edge_index_src_dst.shape == (2, 6)
    assert v1.checkpoint_round_closed and v1.checkpoint_round_end_reports == 3


def test_gs_adapter_bags_edges_bridge_and_role_redaction(tmp_path):
    ep, views, src = build_views(tmp_path, DEFAULT_SCRIPT)
    v = views[1]
    b = AD.adapt_gs_paper_marble_v2(v)
    b_red = AD.adapt_gs_paper_marble_v2(AD.redact_public_role(v))
    assert torch.equal(b.node_history_values, b_red.node_history_values)
    assert b.projection == "raw" and b.y_fit_only is None and b.mode_id == AD.GS_MODE_PAPER
    assert b.node_history_values.shape == (3, 2, 8) and b.node_history_mask.dtype == torch.bool
    assert L.unpad_bags(b.node_history_source_index, b.node_history_mask) == v.actor_history_source_indices.bags()
    arcs = list(zip(b.edge_index_src_dst[0].tolist(), b.edge_index_src_dst[1].tolist()))
    ebags = L.unpad_bags(b.edge_history_source_index, b.edge_history_mask)
    by = dict(zip(arcs, ebags))
    assert by[(0, 1)] == [src["U1"], src["U4"]] and by[(0, 2)] == [src["U1"]] and by[(1, 0)] == [src["U2"], src["U3"]]
    assert b.node_mask.tolist() == [True, True, False]
    g = AD.gs_bridge_masked_mean(b)
    X = v.source_embedding_raw
    assert torch.allclose(g.x_node[0], (X[src["U1"]] + X[src["U4"]]) / 2)
    assert torch.allclose(g.x_node[2], torch.zeros(8)) and g.node_mask[2].item() is False
    e_ac = arcs.index((0, 2))
    assert torch.allclose(g.edge_attr[e_ac], X[src["U1"]]) and g.y is None
    with pytest.raises(AD.InformationBudgetError):
        _ = AD.redact_public_role(v).actor_public_role_index


def test_bg_adapter_selects_earliest_complete_checkpoint_and_groups_fragments(tmp_path):
    ep, views, src = build_views(tmp_path, RICH_SCRIPT)
    out = AD.adapt_bg_authored_turn_mean_v2(views)
    assert isinstance(out, AD.BlindGuardGraphInput) and out.selected_checkpoint_index == 1
    X = views[0].source_embedding_raw
    # A: U1 and U8 share generation gU1 -> one turn of two fragments
    assert out.n_turns_per_actor == (1, 1, 2) and out.n_fragments_per_actor == (2, 1, 2)
    assert torch.allclose(out.x_actor[0], (X[src["U1"]] + X[src["U8"]]) / 2)
    assert torch.allclose(out.x_actor[2], (X[src["U9"]] + X[src["U6"]]) / 2)
    assert out.turn_source_indices[0] == ((src["U1"], src["U8"]),)
    expected = torch.zeros((3, 3))
    for u_, v_ in [(0, 1), (1, 0), (0, 2), (2, 0)]:
        expected[u_, v_] = 1.0
    assert torch.equal(out.adjacency_src_dst, expected) and out.actor_mask.tolist() == [True, True, True]
    assert out.projection == "raw" and out.timing_policy == AD.BG_TIMING
    # once/carry: later checkpoint alone (C silent at cp2) is typed unavailable
    un = AD.adapt_bg_authored_turn_mean_v2([views[1]])
    assert isinstance(un, AD.BlindGuardUnavailable) and un.status == "TYPED_UNAVAILABLE"
    assert un.actor_mask.tolist() == [False, False, False]
    ep_d, views_d, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="UNITD")
    assert isinstance(AD.adapt_bg_authored_turn_mean_v2(views_d), AD.BlindGuardUnavailable)


def test_mh_adapter_bags_roles_flow_counts_and_budget(tmp_path):
    ep, views, src = build_views(tmp_path, DEFAULT_SCRIPT)
    v = views[1]
    m = AD.adapt_mh_v2(v, "R1")
    assert m.projection == "unit" and m.relation_mode == "R1"
    assert m.actor_current_source_values.shape == (3, 1, 8) and m.actor_history_source_values.shape == (3, 2, 8)
    assert L.unpad_bags(m.actor_current_source_index, m.actor_current_source_mask) == [[src["U4"]], [src["U3"]], []]
    assert L.unpad_bags(m.actor_history_source_index, m.actor_history_source_mask) == v.actor_history_source_indices.bags()
    arcs = list(zip(m.arc_index_src_dst[0].tolist(), m.arc_index_src_dst[1].tolist()))
    abags = dict(zip(arcs, L.unpad_bags(m.arc_source_index, m.arc_source_mask)))
    assert abags[(0, 1)] == [src["U1"], src["U4"]] and abags[(0, 2)] == [src["U1"]]
    assert torch.allclose(m.arc_source_values[arcs.index((0, 2)), 0], v.source_embedding_unit[src["U1"]])
    R = list(C.ROLE_VOCABULARY)
    assert m.actor_role_index.tolist() == [R.index("INSERT"), R.index("LOCK"), R.index("FETCH")]
    assert m.sender_role_index.tolist() == [m.actor_role_index[u].item() for u, _ in arcs]
    assert m.receiver_role_index.tolist() == [m.actor_role_index[w].item() for _, w in arcs]
    counts = m.outgoing_receiver_role_counts
    assert counts.shape == (3, 5) and counts.dtype == torch.float32
    assert counts[0, R.index("LOCK")].item() == 2.0 and counts[0, R.index("FETCH")].item() == 1.0
    assert counts[1, R.index("INSERT")].item() == 2.0 and counts[2].sum().item() == 0.0
    assert m.actor_scorable_mask.tolist() == [True, True, False]
    with pytest.raises(ValueError):
        AD.adapt_mh_v2(v, "R2")
    with pytest.raises(AD.InformationBudgetError):
        AD.adapt_mh_v2(AD.redact_public_role(v), "R0")


def test_recipient_swap_changes_arcs_and_flow_but_not_node_history(tmp_path):
    _, vd, sd = build_views(tmp_path, DEFAULT_SCRIPT, name="UNITD")
    _, vs, ss = build_views(tmp_path, SWAP_SCRIPT, name="UNITS")
    d, s = vd[0], vs[0]
    assert d.actor_history_source_indices.bags() == s.actor_history_source_indices.bags()
    assert torch.equal(d.source_embedding_unit, s.source_embedding_unit)
    arcs_d = set(zip(d.arc_index_src_dst[0].tolist(), d.arc_index_src_dst[1].tolist()))
    arcs_s = set(zip(s.arc_index_src_dst[0].tolist(), s.arc_index_src_dst[1].tolist()))
    assert arcs_d == {(0, 1), (1, 0), (0, 2)} and arcs_s == {(0, 1), (1, 0)}
    md, ms = AD.adapt_mh_v2(d, "R0"), AD.adapt_mh_v2(s, "R0")
    assert torch.equal(md.actor_history_source_values, ms.actor_history_source_values)
    assert not torch.equal(md.outgoing_receiver_role_counts, ms.outgoing_receiver_role_counts)
    R = list(C.ROLE_VOCABULARY)
    assert ms.outgoing_receiver_role_counts[0, R.index("LOCK")].item() == 2.0
    gd, gs = AD.adapt_gs_paper_marble_v2(d), AD.adapt_gs_paper_marble_v2(s)
    assert torch.equal(gd.node_history_values, gs.node_history_values)
    assert gd.edge_index_src_dst.shape != gs.edge_index_src_dst.shape


def test_loader_padding_and_collation_round_trip(tmp_path):
    _, views, _ = build_views(tmp_path, DEFAULT_SCRIPT)
    X = views[1].source_embedding_unit
    bags = [[0, 3], [], [2, 1, 0]]
    vals, mask, idx = L.pad_bags(X, bags)
    assert vals.shape == (3, 3, 8) and vals.dtype == torch.float32 and mask.dtype == torch.bool and idx.dtype == torch.int64
    assert L.unpad_bags(idx, mask) == bags and torch.allclose(vals[2, 1], X[1]) and bool((vals[1] == 0).all())
    gs = [AD.adapt_gs_paper_marble_v2(v) for v in views]
    col = L.collate_bags([(g.node_history_values, g.node_history_mask, g.node_history_source_index) for g in gs])
    assert col.values.shape[1] == 2 and col.item_offsets.tolist() == [0, 3, 6]
    assert L.uncollate_bags(col) == [v.actor_history_source_indices.bags() for v in views]
    ei, eg = L.offset_edge_index([g.edge_index_src_dst for g in gs], [3, 3])
    assert ei.shape == (2, 6) and eg.tolist() == [0, 0, 0, 1, 1, 1] and int(ei[:, 3:].min()) >= 3
    mh = [AD.adapt_mh_v2(v, "R0") for v in views]
    colh = L.collate_bags([(m.arc_source_values, m.arc_source_mask, m.arc_source_index) for m in mh])
    assert L.uncollate_bags(colh) == [v.arc_history_source_indices.bags() for v in views]
    with pytest.raises(ValueError):
        L.pad_bags(X, [[0, 1, 2]], length=2)


def test_cache_binds_content_and_spec(tmp_path):
    cache = SourceEmbeddingCache(tmp_path / "c", FAKE_SPEC)
    texts = {sha256_text(t): t for t in T.values()}
    assert cache.extend(texts, FakeEncoder()) == len(texts) and cache.extend(texts, FakeEncoder()) == 0
    cache.save()
    again = SourceEmbeddingCache(tmp_path / "c", FAKE_SPEC)
    k = sha256_text(T["U1"])
    np.testing.assert_array_equal(again.get(k, T["U1"])[0], cache.get(k, T["U1"])[0])
    with pytest.raises(CacheMismatchError):
        again.get(k, T["U2"])
    with pytest.raises(CacheMismatchError):
        SourceEmbeddingCache(tmp_path / "c", EncoderSpec(encoder_family="test-fake", model_id="fake", revision="other",
                                                         max_seq_length=6, dim=8))
    with pytest.raises(CacheMismatchError):
        cache.extend({"deadbeef": "text that does not hash to the key"}, FakeEncoder())
    acc = cache.tokens(sha256_text("one two three four five six"))if sha256_text("one two three four five six") in cache.rows else None
    assert acc is None


SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / PINNED_REVISION


@pytest.mark.skipif(not SNAPSHOT.is_dir(), reason="pinned MiniLM snapshot not in the local HF cache")
def test_real_minilm_512_accounting_raw_unit_and_truncation():
    pytest.importorskip("sentence_transformers")
    enc = MiniLM512Encoder(device="cpu", batch_size=8)
    tok = enc._load().tokenizer

    def words(n):
        return " ".join(["a"] * n)
    texts = [words(509), words(510), words(511), words(600), words(600)[:-1] + "b", "short"]
    assert [len(tok(t, add_special_tokens=False, truncation=False)["input_ids"]) for t in texts[:3]] == [509, 510, 511]
    r = enc.encode(texts)
    assert r.tokens_original[:4] == (509, 510, 511, 600) and r.tokens_encoded[:4] == (509, 510, 510, 510)
    assert r.tokens_omitted[:4] == (0, 0, 1, 90) and r.raw.shape == (6, 384)
    np.testing.assert_allclose(np.linalg.norm(r.unit, axis=1), 1.0, atol=1e-5)
    assert np.linalg.norm(r.raw[5]) > 1.05 or np.linalg.norm(r.raw[5]) < 0.95   # raw is not the Normalize output
    np.testing.assert_allclose(r.raw[3], r.raw[4], atol=1e-6)      # tail beyond 510 is not seen (honest truncation)
    assert not np.allclose(r.raw[0], r.raw[5])
    m = enc._load()
    ref = m.encode(["short"], convert_to_numpy=True, normalize_embeddings=True)[0]
    np.testing.assert_allclose(r.unit[5], ref, atol=1e-5)
