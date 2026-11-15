"""Row-3 wiring tests on synthetic units: typed truth boundary, bounded trainer, three real
model paths (pinned G / pinned Blind / MH V2), R1 identity-init and capacity, device checks."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2 import models_v2 as MV  # noqa: E402
from mhguard.view_v2 import training_smoke as TS  # noqa: E402

from .fixtures import DEFAULT_SCRIPT, RICH_SCRIPT, SWAP_SCRIPT  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

pinned = pytest.mark.skipif(not (MV.PINNED_G_DIR / "model.py").is_file() or not (MV.PINNED_BG_DIR / "TAM.py").is_file(),
                            reason="pinned upstream checkouts not present")
SMALL_G = dict(dim=8, hidden=16, heads=2)
SMALL_BG = dict(dim=8, hidden=16, out=8)
SMALL_MH = dict(dim=8, h=16, z_dim=8)


def test_truth_boundary(tmp_path):
    _, views, _ = build_views(tmp_path, DEFAULT_SCRIPT)
    v = views[1]
    b = MV.gs_adapt_score(v)
    assert b.y_fit_only is None
    lab = torch.tensor([True, False, False])
    t = MV.TruthChannel(v.view_id, tuple(v.actor_ids), lab, TS.SYNTHETIC_LABEL, TS.SYNTHETIC_PARTITION)
    assert torch.equal(MV.gs_adapt_fit(v, t).y_fit_only, lab)
    with pytest.raises(ValueError):
        MV.gs_adapt_fit(v, MV.TruthChannel(v.view_id, tuple(reversed(v.actor_ids)), lab, TS.SYNTHETIC_LABEL, TS.SYNTHETIC_PARTITION))
    with pytest.raises(PermissionError):
        MV.gs_adapt_fit(v, MV.TruthChannel(v.view_id, tuple(v.actor_ids), lab, "direct_compromise_label", "D_dev"))
    with pytest.raises(PermissionError):
        MV.gs_adapt_fit(v, MV.TruthChannel(v.view_id, tuple(v.actor_ids), lab, "direct_compromise_label", TS.SYNTHETIC_PARTITION))


def test_update_cap_enforced():
    m = torch.nn.Linear(2, 1)
    with pytest.raises(ValueError):
        TS.BoundedTrainer(m, torch.optim.SGD(m.parameters(), lr=0.1), TS.MAX_UPDATES + 1)


@pinned
def test_gs_paths_update_and_edge_ablation_has_no_edge_gradient(tmp_path):
    _, views, _ = build_views(tmp_path, DEFAULT_SCRIPT)
    sv, st = TS.gs_synthetic_mixed_label([views[1]], seed=1, n_positive=1, shift=1.0, scale=1.0)
    batch = TS.gs_batch(sv, st, "cpu")
    rep = TS.run_gs_path(batch, device="cpu", seed=1, n_updates=3, path_id="t", **SMALL_G)
    assert rep.finite_all and rep.n_updates_applied == 3 and len(rep.losses) == 3
    assert any(m.received_grad for m in rep.modules.values()) and rep.forward_change_mean > 0
    assert all(m.param_delta_norm > 0 for m in rep.modules.values() if m.received_grad)
    assert rep.accounting[0]["n_positive"] == 1
    # edge-ablated model: the edge-attribute linear map receives exactly zero gradient
    torch.manual_seed(0)
    m = MV.GSafeguardPaperPort(edge_ablation=True, **SMALL_G)
    g = AD.GSGraphInput("x", "masked_mean", batch.x_node, batch.edge_index, batch.edge_attr, batch.node_mask, batch.y)
    MV.gs_loss(m(g), g.y, g.node_mask).backward()
    assert torch.count_nonzero(m.gat.convs[0].lin_edge_attr.weight.grad) == 0
    # edge-aware model on the same batch: non-zero
    torch.manual_seed(0)
    m2 = MV.GSafeguardPaperPort(edge_ablation=False, **SMALL_G)
    MV.gs_loss(m2(g), g.y, g.node_mask).backward()
    assert torch.count_nonzero(m2.gat.convs[0].lin_edge_attr.weight.grad) > 0


@pinned
def test_bg_path_updates_fc_heads_only(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    bg = AD.adapt_bg_authored_turn_mean_v2(views)
    assert isinstance(bg, AD.BlindGuardGraphInput)
    rep = TS.run_bg_path([bg, bg], device="cpu", seed=3, n_updates=3, path_id="t", k_corrupt=1, **SMALL_BG)
    assert rep.finite_all and rep.n_updates_applied == 3
    assert rep.modules["m.fc"].received_grad and rep.modules["m.fc1"].received_grad
    assert not rep.modules["m.gat"].received_grad          # honest: unused on the SCL path
    assert rep.accounting[0]["n_corrupted"] == 2 and rep.accounting[0]["n_clean"] == 4


def test_mh_paths_accounting_skip_and_r1_capacity(tmp_path):
    _, v1, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="U1")
    _, v2, _ = build_views(tmp_path, SWAP_SCRIPT, name="U2")
    # one view: three distinct roles -> no strict positive -> every update skipped, loss never reported as 0
    rep1 = TS.run_mh_path([v1[1]], "R0", device="cpu", seed=5, n_updates=3, path_id="t", targets_per_view=1, **SMALL_MH)
    assert rep1.n_updates_skipped == 3 and rep1.n_updates_applied == 0 and rep1.loss_initial is None
    assert rep1.accounting[0]["n_contributing"] == 0
    # two views: same-role anchors across episodes -> contributing anchors, real updates
    for mode in ("R0", "R1"):
        rep = TS.run_mh_path([v1[1], v2[1]], mode, device="cpu", seed=5, n_updates=3, path_id="t", targets_per_view=1, **SMALL_MH)
        assert rep.n_updates_applied == 3 and rep.finite_all and rep.accounting[0]["n_contributing"] > 0
        assert rep.modules["phi"].received_grad and rep.modules["msg"].received_grad and rep.modules["g_theta"].received_grad
        if mode == "R1":
            assert rep.modules["film"].received_grad
        else:
            assert "film" not in rep.modules
    torch.manual_seed(0)
    m = MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH)
    inp = AD.adapt_mh_v2(v1[1], "R1")
    assert TS.mh_role_permutation_diff(m, inp)["max_abs_diff"] < 1e-6      # identity init == role-blind
    TS.perturb_film(m, 0.1)
    assert TS.mh_role_permutation_diff(m, inp)["max_abs_diff"] > 1e-6      # capacity to use the role pair
    with pytest.raises(ValueError):
        MV.MHGuardModelV2(n_roles=5, relation_mode="R2", **SMALL_MH)


@pinned
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cpu_gpu_allclose_on_small_fixture(tmp_path):
    _, views, _ = build_views(tmp_path, DEFAULT_SCRIPT)
    sv, st = TS.gs_synthetic_mixed_label([views[1]], seed=1, n_positive=1, shift=1.0, scale=1.0)
    gb = TS.gs_batch(sv, st, "cpu")

    def gs_run(m, d):
        g = AD.GSGraphInput("x", "masked_mean", gb.x_node.to(d), gb.edge_index.to(d), gb.edge_attr.to(d), gb.node_mask.to(d), gb.y.to(d))
        logits = m(g)
        return MV.gs_loss(logits, g.y, g.node_mask), logits
    r = TS.cpu_gpu_allclose(lambda: MV.GSafeguardPaperPort(**SMALL_G), gs_run, seed=1)
    assert r["status"] == "MEASURED" and r["grad_max_abs_diff"] < 1e-4 and r["param_after_step_max_abs_diff"] < 1e-4
    mh_c, mh_k, mh_t = TS._mh_inputs([views[1]], "R1", 0.2, 1, 1)

    def mh_run(m, d):
        mc, mk = TS._to_device(mh_c[0], d), TS._to_device(mh_k[0], d)
        z, sc, _ = m(mc)
        zk, sck, _ = m(mk)
        loss = (z.sum() + zk.sum())          # wiring only: every head participates
        return loss, z
    r2 = TS.cpu_gpu_allclose(lambda: MV.MHGuardModelV2(n_roles=5, relation_mode="R1", **SMALL_MH), mh_run, seed=1)
    assert r2["grad_max_abs_diff"] < 1e-4
