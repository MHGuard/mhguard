"""Batched forward (2026-09-17): merging many graphs into one input with a graph index must reproduce the per-graph forward
exactly (z, scorable, gate, view masks, global view), the loss on the sliced outputs must equal the per-graph loss, and the
monitor loss must be unchanged."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import batching as BT  # noqa: E402
from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import corruption as CO  # noqa: E402
from mhguard.p8j1 import sampler as SA  # noqa: E402
from mhguard.p8j1.losses import BatchItem, p8j1_loss  # noqa: E402
from mhguard.p8j1.model import MHGuardP8J1  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402

from .fixtures import A, B, DEFAULT_SCRIPT, RICH_SCRIPT  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

SMALL = dict(h=16, z=8)


def _graphs(tmp_path):
    pair = copy.deepcopy(DEFAULT_SCRIPT)
    pair["rounds"][0]["sessions"][0]["messages"] = [("D1", "U1", A, "initial"), ("D2", "U2", B, "reply"), ("D6", "U6", A, "reply")]
    pair["rounds"][0]["sessions"][1]["messages"] = [("D3", "U8", A, "initial"), ("D7", "U9", A, "reply")]
    views = []
    for name, script in (("BD", DEFAULT_SCRIPT), ("BR", RICH_SCRIPT), ("BP", pair)):
        _, vs, _ = build_views(tmp_path, script, name=name)
        views += list(vs)
    return views


def _per_graph(model, inputs):
    return [model(m) for m in inputs]


def _merged(model, inputs):
    merged, gidx, na, ne = BT.merge_inputs(inputs)
    return BT.split_output(model(merged, graph_index=gidx), na, ne)


def test_merged_forward_equals_per_graph_forward(tmp_path):
    views = _graphs(tmp_path)
    for cid in ("P8J1_R1_SET_MIX_L2_GATE", "P8J1_R0_MEAN_GAUSS_L0_CONCAT", "P8J1_R1_MEAN_PAIR_L1_GATE", "P8J1_R0_SET_ROLE_L2_CONCAT"):
        cfg = CE.cell_from_id(cid, **SMALL)
        torch.manual_seed(0)
        model = MHGuardP8J1(cfg, dim=views[0].source_embedding_unit.shape[1]).eval()
        inputs = [AD.adapt_mh_v2(v, cfg.relation) for v in views]
        ref, got = _per_graph(model, inputs), _merged(model, inputs)
        assert len(got) == len(ref)
        for r, g in zip(ref, got):
            assert torch.equal(r.scorable, g.scorable) and torch.equal(r.view_mask, g.view_mask)
            assert torch.allclose(r.z, g.z, atol=1e-5) and torch.allclose(r.u, g.u, atol=1e-6)
            assert torch.allclose(r.views["global_v"], g.views["global_v"], atol=1e-5) and torch.allclose(r.views["out_v"], g.views["out_v"], atol=1e-5)
            assert torch.allclose(r.views["h_e"], g.views["h_e"], atol=1e-5)
            if r.gate is not None:
                assert torch.allclose(r.gate, g.gate, atol=1e-5)
            if r.p is not None:
                assert torch.allclose(r.p, g.p, atol=1e-5)


def test_merged_loss_and_gradients_equal_per_graph(tmp_path):
    views = _graphs(tmp_path)
    cfg = CE.cell_from_id("P8J1_R1_SET_MIX_L2_GATE", context_view_dropout=0.0, **SMALL)
    torch.manual_seed(1)
    model = MHGuardP8J1(cfg, dim=views[0].source_embedding_unit.shape[1]).train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    gen = torch.Generator().manual_seed(2)
    pool = CO.DonorPool.from_views(views)
    corr = [CO.corrupt_view(v, "GAUSS", gen, alpha=0.5, donor_pool=pool, n_targets=2) for v in views]
    cis = [AD.adapt_mh_v2(v, cfg.relation) for v in views]
    kis = [AD.adapt_mh_v2(vc, cfg.relation) for vc, _ in corr]
    items_ref = [BatchItem(model(c), model(k), r, c.actor_role_index) for c, k, (_, r) in zip(cis, kis, corr)]
    loss_ref, rep_ref = p8j1_loss(cfg, items_ref, 0.1)
    grads_ref = torch.autograd.grad(loss_ref, [p for p in model.parameters() if p.requires_grad], allow_unused=True)
    oc, ok = _merged(model, cis), _merged(model, kis)
    items = [BatchItem(oc[i], ok[i], corr[i][1], cis[i].actor_role_index) for i in range(len(views))]
    loss, rep = p8j1_loss(cfg, items, 0.1)
    grads = torch.autograd.grad(loss, [p for p in model.parameters() if p.requires_grad], allow_unused=True)
    assert abs(float(loss) - float(loss_ref)) < 1e-5 and rep["n_contributing"] == rep_ref["n_contributing"] and rep["n_corrupted_targets"] == rep_ref["n_corrupted_targets"]
    for a, b in zip(grads_ref, grads):
        if a is None or b is None:
            assert a is None and b is None
        else:
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_monitor_loss_unchanged_by_batching(tmp_path):
    views = _graphs(tmp_path)
    cfg = CE.cell_from_id("P8J1_R1_SET_MIX_L1_GATE", **SMALL)
    torch.manual_seed(3)
    model = MHGuardP8J1(cfg, dim=views[0].source_embedding_unit.shape[1])
    by_unit = {f"u{i}": [v] for i, v in enumerate(views)}
    mon = SA.MonitorSet.build(cfg, by_unit, {u: i for i, u in enumerate(by_unit)}, list(range(len(by_unit))), seed=5, alpha=0.5)
    ref_items = []
    model.eval()
    with torch.no_grad():
        for v, vc, rec in mon.items:
            ci, ki = AD.adapt_mh_v2(v, cfg.relation), AD.adapt_mh_v2(vc, cfg.relation)
            ref_items.append(BatchItem(model(ci), model(ki), rec, ci.actor_role_index))
        ref, _ = p8j1_loss(cfg, ref_items, 0.1)
    got = mon.loss(model, cfg, 0.1, "cpu", chunk=2)["monitor_loss"]
    assert abs(got - float(ref)) < 1e-5
