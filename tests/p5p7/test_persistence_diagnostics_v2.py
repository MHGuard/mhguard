"""Row-5 tests: save/reload equality, interrupt/resume, empty / zero-edge inputs, swap first-loss trace."""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2 import diagnostics as DG  # noqa: E402
from mhguard.view_v2 import evaluation as EV  # noqa: E402
from mhguard.view_v2 import loaders as L  # noqa: E402
from mhguard.view_v2 import models_v2 as MV  # noqa: E402
from mhguard.view_v2 import persistence as PS  # noqa: E402
from mhguard.view_v2 import scoring as SC  # noqa: E402
from mhguard.view_v2 import training_smoke as TS  # noqa: E402

from .fixtures import DEFAULT_SCRIPT, EMPTY_SCRIPT, RICH_SCRIPT, SWAP_SCRIPT  # noqa: E402
from .test_scoring_v2 import _bank  # noqa: E402
from .test_training_smoke_v2 import SMALL_BG, SMALL_G, SMALL_MH, pinned  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

def test_score_records_and_references_round_trip(tmp_path):
    _, views, _ = build_views(tmp_path, DEFAULT_SCRIPT)
    torch.manual_seed(0)
    m = MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH)
    ref = SC.build_semantic_reference(_bank(30, ["INSERT", "LOCK", "FETCH"], dim=SMALL_MH["z_dim"]))
    recs = [SC.score_mh(m, v, "R1", ref, None, task_id=60, mode="SEM") for v in views]
    PS.save_score_records(recs, tmp_path / "recs.json")
    back = PS.load_score_records(tmp_path / "recs.json")
    assert PS.records_equal(recs, back)["equal"] and back[0].extra["per_actor"][0]["p_sem"] == recs[0].extra["per_actor"][0]["p_sem"]
    digest = PS.save_semantic_reference(ref, tmp_path / "ref")
    ref2 = PS.load_semantic_reference(tmp_path / "ref")
    assert digest == PS.save_semantic_reference(ref2, tmp_path / "ref_again")
    z = np.ones(SMALL_MH["z_dim"]) / np.sqrt(SMALL_MH["z_dim"])
    assert ref.raw(z, "INSERT", exclude_task=60) == ref2.raw(z, "INSERT", exclude_task=60)
    assert ref.p_value(0.3, "INSERT", exclude_task=60) == ref2.p_value(0.3, "INSERT", exclude_task=60)
    # model state: identical scores after reload; a fresh model differs
    PS.save_model_state(m, tmp_path / "mh.pt")
    torch.manual_seed(1)
    m2 = PS.load_model_state(MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH), tmp_path / "mh.pt")
    recs2 = [SC.score_mh(m2, v, "R1", ref, None, task_id=60, mode="SEM") for v in views]
    assert PS.records_equal(recs, recs2, atol=PS.SAME_DEVICE_ATOL)["equal"]
    torch.manual_seed(2)
    m3 = MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH)
    recs3 = [SC.score_mh(m3, v, "R1", ref, None, task_id=60, mode="SEM") for v in views]
    assert not PS.records_equal(recs, recs3)["equal"]


def _mh_run(views, n, stop_after=None, save=None, resume=None, seed=7, batch_seed=7):
    TS.set_determinism(seed)
    model = MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    clean, corrupt, targets = TS._mh_inputs(views, "R1", 0.2, 1, batch_seed)   # the fixed batch is run configuration, not RNG state

    def step():
        zc, rc, zk, rk = [], [], [], []
        for m, mk, t in zip(clean, corrupt, targets):
            z, sc, _ = model(m)
            zc.append(z[sc])
            rc.append(m.actor_role_index[sc])
            zk_, sck, _ = model(mk)
            tm = torch.zeros(len(m.actor_ids), dtype=torch.bool)
            tm[t] = True
            zk.append(zk_[tm & sck])
            rk.append(mk.actor_role_index[tm & sck])
        loss, rep = MV.mh_supcon_l0(torch.cat(zc), torch.cat(rc), torch.cat(zk), torch.cat(rk))
        return loss, dict(rep), None
    tr = TS.BoundedTrainer(model, opt, n, clip_norm=1.0)
    rep = tr.run(step, lambda: torch.cat([model(m)[0] for m in clean]), path_id="t", method="MH", device="cpu", seed=seed,
                 batch_description="t", stop_after=stop_after, save_state_to=save, resume_from=resume)
    return rep, model


def test_interrupt_and_resume_reproduce_the_uninterrupted_run(tmp_path):
    _, v1, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="U1")
    _, v2, _ = build_views(tmp_path, SWAP_SCRIPT, name="U2")
    views = [v1[1], v2[1]]
    full, m_full = _mh_run(views, 6)
    part, _ = _mh_run(views, 6, stop_after=3, save=tmp_path / "state.pt")
    assert part.n_updates_applied == 3 and "INTERRUPTED_AFTER_3_UPDATES_STATE_SAVED" in part.notes
    rest, m_rest = _mh_run(views, 6, resume=tmp_path / "state.pt", seed=999)   # different init seed: the saved state must win
    assert rest.n_updates_applied == 6 and "RESUMED_FROM_SAVED_STATE" in rest.notes
    assert rest.losses == full.losses
    for (n, p), (_, q) in zip(m_full.named_parameters(), m_rest.named_parameters()):
        assert torch.equal(p, q), n
    assert rest.modules["film"].param_delta_norm == full.modules["film"].param_delta_norm


@pinned
def test_bg_resume_restores_the_corruption_generator(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    bg = AD.adapt_bg_authored_turn_mean_v2(views)
    full = TS.run_bg_path([bg, bg], device="cpu", seed=3, n_updates=4, path_id="t", k_corrupt=1, **SMALL_BG)
    # interrupt after 2 updates, then resume with a fresh generator object: the saved state restores it
    TS.set_determinism(3)
    model = MV.BlindGuardPatchedPort(**SMALL_BG)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(3)
    xs = [bg.x_actor, bg.x_actor]
    eis = [MV.BlindGuardPatchedPort.edge_index_from_adjacency(bg.adjacency_src_dst)] * 2

    def make(model, gen):
        def step():
            tot = 0.0
            for x, ei in zip(xs, eis):
                xc, idx = MV.blind_native_corruption(x, gen, k=1)
                tot = tot + model.loss(model(xc, ei), idx)
            return tot / 2, {}, None
        return step
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5)
    TS.BoundedTrainer(model, opt, 4, sched, generators={"corruption": gen}).run(
        make(model, gen), lambda: torch.cat([model(x, ei) for x, ei in zip(xs, eis)]), path_id="t", method="BG", device="cpu",
        seed=3, batch_description="t", stop_after=2, save_state_to=tmp_path / "bg.pt")
    TS.set_determinism(11)
    model2 = MV.BlindGuardPatchedPort(**SMALL_BG)
    opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3, weight_decay=1e-4)
    gen2 = torch.Generator().manual_seed(11)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10, eta_min=1e-5)
    rep2 = TS.BoundedTrainer(model2, opt2, 4, sched2, generators={"corruption": gen2}).run(
        make(model2, gen2), lambda: torch.cat([model2(x, ei) for x, ei in zip(xs, eis)]), path_id="t", method="BG", device="cpu",
        seed=11, batch_description="t", resume_from=tmp_path / "bg.pt")
    assert rep2.losses == full.losses


@pinned
def test_empty_episode_and_zero_edge_inputs_are_typed_not_crashes(tmp_path):
    _, views, _ = build_views(tmp_path, EMPTY_SCRIPT)
    v = views[0]
    assert v.n_sources == 0 and int(v.arc_index_src_dst.shape[1]) == 0 and not bool(v.actor_scorable_mask.any())
    g = AD.adapt_gs_paper_marble_v2(v)
    gi = AD.gs_bridge_masked_mean(g)
    assert gi.edge_attr.shape == (0, 8) and gi.node_mask.tolist() == [False] * 3
    torch.manual_seed(0)
    gs = MV.GSafeguardPaperPort(**SMALL_G)
    logits = gs(gi)
    assert logits.shape == (3,) and torch.isfinite(logits).all()
    rg = SC.score_gs(gs, v)
    assert rg.coverage == 0.0 and all(s is None for s in rg.score)
    mh = MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH)
    z, sc, _ = mh(AD.adapt_mh_v2(v, "R1"))
    assert z.shape == (3, SMALL_MH["z_dim"]) and not bool(sc.any())
    rm = SC.score_mh(mh, v, "R1", SC.build_semantic_reference(_bank(30, ["INSERT"], dim=SMALL_MH["z_dim"])), None, task_id=60, mode="DUAL")
    assert rm.coverage == 0.0 and all(r.startswith("NOT_SCORABLE") for r in rm.reason)
    bg = AD.adapt_bg_authored_turn_mean_v2(views)
    assert isinstance(bg, AD.BlindGuardUnavailable)
    e = EV.evaluate([rg, rm])
    assert e["coverage"]["value"] == 0.0 and e["auroc"]["value"] is None and e["score_stats"] is None
    col = L.collate_bags([])
    assert col.item_offsets.tolist() == [0] and L.uncollate_bags(col) == []


def test_recipient_swap_first_loss_stage(tmp_path):
    _, vd, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="UD")
    _, vs, _ = build_views(tmp_path, SWAP_SCRIPT, name="US")
    torch.manual_seed(0)
    r0 = MV.MHGuardModelV2(n_roles=5, relation_mode="R0", **SMALL_MH)
    t0 = DG.recipient_swap_trace(vd[0], vs[0], r0, "R0")
    a, b, c = t0["per_actor"]
    # sender A: membership / bags / flow counts differ, but identical content on both arcs collapses at the out-readout
    assert a["canonical_arc_membership"] and a["flow_role_counts"] and a["pooled_arc_vectors"] and a["relation_h_e"]
    assert a["first_loss_stage"] == "readout" and not a["readout_out"] and not a["z"]
    # receiver C lost an incoming arc: its in-readout and z differ, nothing is lost on its chain
    assert c["readout_in"] and c["z"] and c["first_loss_stage"] is None
    assert t0["arcs_only_in_a"] == [(0, 2)] and t0["arcs_only_in_b"] == []
    torch.manual_seed(0)
    r1 = MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH)
    t1 = DG.recipient_swap_trace(vd[0], vs[0], r1, "R1")
    assert t1["per_actor"][0]["first_loss_stage"] == "readout"              # identity FiLM == R0
    TS.perturb_film(r1, 0.1)
    t1p = DG.recipient_swap_trace(vd[0], vs[0], r1, "R1")
    assert t1p["per_actor"][0]["readout_out"] and t1p["per_actor"][0]["z"] and t1p["per_actor"][0]["first_loss_stage"] is None
