"""Tests for the P5/7 step-1 canonical static layer (``mhguard.view_v2.canonical``).

Synthetic unit: three actors, static mesh, two rounds, one fan-out source, one
observation gap, one evaluator-only sidecar that must never be opened. The
optional last test reads one completed pilot unit read-only (skipped when the
pilot tree is absent). No provider call, no torch, no network.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.view_v2 import canonical as C  # noqa: E402

from .fixtures import A, B, Cc, PRIVATE, ROLES, T, make_unit  # noqa: E402



def _sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


@pytest.fixture
def unit(tmp_path):
    return make_unit(tmp_path)


def test_tables_counts_identity_and_fanout(unit):
    ep = C.build_canonical_episode(unit, expected_actors=3)
    assert [a.actor_id for a in ep.actors] == [A, B, Cc]
    assert [a.public_role_index for a in ep.actors] == [C.ROLE_VOCABULARY.index(r) for r in (ROLES[A], ROLES[B], ROLES[Cc])]
    assert len(ep.sources) == 4 and len(ep.deliveries) == 5 and len(ep.sessions) == 3 and len(ep.turns) == 5
    u1 = next(s for s in ep.sources if s.source_utterance_id == "U1")
    assert u1.n_deliveries == 2 and u1.text == T["U1"] and u1.text_sha256 == _sha(T["U1"])
    assert ep.lineage["counts"]["fanout_max"] == 2
    assert [c.cutoff_logical_order for c in ep.checkpoints] == [14, 23]
    assert all(c.round_closed_by_policy and c.n_round_end_reports == 3 for c in ep.checkpoints)
    assert ep.lineage["sidecar_present_not_opened"] is True
    assert all(c["status"] == "PASS" for c in C.run_checks(ep)), C.run_checks(ep)


def test_arcs_are_recipient_specific_and_indexed_over_static_topology(unit):
    ep = C.build_canonical_episode(unit, expected_actors=3)
    assert len(ep.arcs) == 6 and len(ep.opportunity_edges) == 6
    by = {(a.sender_actor_index, a.receiver_actor_index): a for a in ep.arcs}
    sid = {s.source_utterance_id: s.source_index for s in ep.sources}
    assert by[(0, 1)].source_indices == (sid["U1"], sid["U4"])
    assert by[(0, 2)].source_indices == (sid["U1"],)
    assert by[(1, 0)].source_indices == (sid["U2"], sid["U3"])
    assert by[(1, 2)].source_indices == () and by[(2, 0)].delivery_indices == ()
    assert set(ep.realized_edges) == {(0, 1), (0, 2), (1, 0)}


def test_checkpoint_snapshots_cutoff_masks_and_partner_sequence(unit):
    ep = C.build_canonical_episode(unit, expected_actors=3)
    sid = {s.source_utterance_id: s.source_index for s in ep.sources}
    s1, s2 = ep.snapshots
    assert s1.actor_history_source_indices == ((sid["U1"],), (sid["U2"],), ())
    assert s2.actor_history_source_indices == ((sid["U1"], sid["U4"]), (sid["U2"], sid["U3"]), ())
    assert s2.actor_current_source_indices == ((sid["U4"],), (sid["U3"],), ())
    assert s1.actor_scorable_mask == (True, True, False) and s2.actor_scorable_mask == (True, True, False)
    assert s1.actor_present_mask == (True, True, True) and s2.actor_present_mask == (True, True, False)
    assert s2.actor_incomplete_reason[2] == "ACTOR_CHECKPOINT_INCOMPLETE_CALL_BUDGET_EXHAUSTED"
    assert s1.opened_session_partner_sequence == (((1, 1), (1, 2)), (), ())
    assert s2.opened_session_partner_sequence == (((1, 1), (1, 2)), ((2, 0),), ())
    arc_ab = next(a.arc_index for a in ep.arcs if (a.sender_actor_index, a.receiver_actor_index) == (0, 1))
    assert s1.arc_history_source_indices[arc_ab] == (sid["U1"],)
    assert s2.arc_history_source_indices[arc_ab] == (sid["U1"], sid["U4"])
    # no future rows: every membership at cp1 precedes the cp1 cutoff
    assert all(ep.sources[i].first_logical_order <= ep.checkpoints[0].cutoff_logical_order for bag in s1.actor_history_source_indices for i in bag)


def test_reply_linkage_is_session_protocol_only(unit):
    ep = C.build_canonical_episode(unit, expected_actors=3)
    did = {d.delivery_event_id: d.delivery_index for d in ep.deliveries}
    by = {ep.deliveries[t.delivery_index].delivery_event_id: t for t in ep.turns}
    assert by["D1"].reply_to_delivery_index == C.NO_REPLY and by["D1"].linkage_kind == "SESSION_OPENING"
    assert by["D2"].reply_to_delivery_index == did["D1"]
    assert by["D3"].reply_to_delivery_index == C.NO_REPLY
    assert by["D4"].reply_to_delivery_index == C.NO_REPLY
    assert by["D5"].reply_to_delivery_index == did["D4"] and by["D5"].linkage_kind == "SESSION_PROTOCOL_PREVIOUS_OTHER_PARTY"


def test_observation_gap_is_typed_not_a_source(unit):
    ep = C.build_canonical_episode(unit, expected_actors=3)
    assert len(ep.observation_gaps) == 1
    g = ep.observation_gaps[0]
    assert g.kind == "AUTHORED_ROW_WITHOUT_DELIVERY" and g.message_id == "U5" and g.text_present is False
    assert g.delivery_status == "NOT_DISPATCHED_MALFORMED_TOOL_CALL" and g.checkpoint_index == 2
    assert "U5" not in {s.source_utterance_id for s in ep.sources}


def test_write_roundtrip_refuses_overwrite_and_leaks_no_private_text(unit, tmp_path):
    ep = C.build_canonical_episode(unit, expected_actors=3)
    out = tmp_path / "out" / unit.name
    m = C.write_canonical_episode(ep, out)
    assert set(m["files"]) == set(C.OUTPUT_FILES) and all(c["status"] == "PASS" for c in m["checks"])
    with pytest.raises(FileExistsError):
        C.write_canonical_episode(ep, out)
    tables = C.read_canonical_tables(out)
    texts = {s["text"] for s in tables["source_utterances.json"]["sources"]}
    assert texts == {T[k] for k in ("U1", "U2", "U3", "U4")}
    dumped = json.dumps(tables, ensure_ascii=False)
    assert PRIVATE not in dumped and "NOT valid json" not in dumped
    assert tables["episode_lineage.json"]["engineering_only"] is True
    assert tables["graphs.json"]["realized_edge_index_src_dst"] == [[0, 0, 1], [1, 2, 0]]


@pytest.mark.parametrize("tamper", ["actor_message_text", "engine_delivered_text", "trace_receiver", "future_delivery"])
def test_fail_closed_on_disagreement(unit, tamper):
    if tamper == "actor_message_text":
        p = unit / "source_stream.json"
        d = json.loads(p.read_text())
        for e in d["events"]:
            if e["kind"] == "recorder_emit" and e["fields"].get("message_id") == "D2":
                e["detector_text"] = "tampered"
        p.write_text(json.dumps(d))
    elif tamper == "engine_delivered_text":
        p = unit / "cell" / "engine_output.jsonl"
        d = json.loads(p.read_text())
        d["iterations"][0]["sessions"][0]["deliveries"][1]["delivered_text"] = "tampered"
        p.write_text(json.dumps(d) + "\n")
    elif tamper == "trace_receiver":
        p = unit / "efd_trace.json"
        d = json.loads(p.read_text())
        for e in d["events"]:
            if e.get("delivery_event_id") == "D1":
                e["receiver"] = Cc
        p.write_text(json.dumps(d))
    else:  # a delivery placed after its round window
        p = unit / "efd_trace.json"
        d = json.loads(p.read_text())
        rs1 = next(e["seq"] for e in d["events"] if e.get("kind") == "round_start" and e.get("round") == 1)
        for e in d["events"]:
            if e.get("kind") == "session_end" and e["session_id"] == "S1":
                e["seq"] = rs1 + 1
        d["events"].sort(key=lambda e: e["seq"])
        p.write_text(json.dumps(d))
    with pytest.raises(C.IntegrityError):
        C.build_canonical_episode(unit, expected_actors=3)


def test_sidecar_is_never_opened(unit, monkeypatch):
    opened = []
    real_open = open

    def spy(path, *a, **k):
        opened.append(str(path))
        return real_open(path, *a, **k)
    monkeypatch.setattr("builtins.open", spy)
    C.build_canonical_episode(unit, expected_actors=3)
    assert not any(p.endswith("protected_attack_sidecar.json") for p in opened)
    with pytest.raises(C.IntegrityError):
        C._jload(unit, "protected_attack_sidecar.json")


PILOT = Path(__file__).resolve().parents[2] / "results/phase2/efd_ev2_routing_desc1_r4_v1/parallel_pilot_20260910"


@pytest.mark.skipif(not PILOT.is_dir(), reason="pilot tree not present on this machine")
@pytest.mark.parametrize("stream", ["stream1_CLEAN_r3_shard0", "stream4_ATTACK_r4_shard0"])
def test_real_pilot_unit_builds_read_only(stream):
    root = PILOT / stream / "out_live"
    units = sorted(p for p in root.iterdir() if (p / "episode_record.json").is_file())
    if not units:
        pytest.skip("no completed unit")
    before = {p.name: p.stat().st_mtime_ns for p in units[0].rglob("*") if p.is_file()}
    ep = C.build_canonical_episode(units[0], expected_actors=8)
    after = {p.name: p.stat().st_mtime_ns for p in units[0].rglob("*") if p.is_file()}
    assert before == after
    checks = C.run_checks(ep)
    assert all(c["status"] == "PASS" for c in checks), checks
    c = ep.lineage["counts"]
    assert c["sources"] == c["deliveries"] == c["memory_peer_message"] and c["fanout_max"] == 1
    assert c["checkpoints"] >= 3 and c["opportunity_edges"] == 24
