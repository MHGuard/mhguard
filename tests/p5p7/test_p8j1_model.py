"""P8J1 model axes: 96 cells instantiate and run; SET/GATE semantics; corruption recipes; L0/L1/L2."""
from __future__ import annotations

import copy
import os
import sys

import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import corruption as CO  # noqa: E402
from mhguard.p8j1 import losses as LO  # noqa: E402
from mhguard.p8j1 import model as MO  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402

from .fixtures import A, B, Cc, DEFAULT_SCRIPT, RICH_SCRIPT, T  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

SMALL = dict(h=16, z=8)
PAIR_SCRIPT = copy.deepcopy(DEFAULT_SCRIPT)          # A sends distinct sources to B (LOCK) and C (FETCH)
PAIR_SCRIPT["rounds"][0]["sessions"][1]["messages"] = [("D3", "U8", A, "initial")]


def _inputs(views, mode):
    return [AD.adapt_mh_v2(v, mode) for v in views]


def test_registry_has_96_cells_anchors_first(tmp_path):
    cells = CE.all_cells()
    assert len(cells) == 96 and len({c.candidate_id for c in cells}) == 96
    f = tmp_path / "x.py"
    f.write_text("x")
    reg = CE.build_registry([f], [f])
    assert reg["cell_count"] == 96 and [c["candidate_id"] for c in reg["candidates"][:2]] == list(CE.ANCHORS)
    assert reg["anchor_is_winner_or_default_champion"] is False and all(c["implementation_digest"] for c in reg["candidates"])
    assert CE.cell_from_id("P8J1_R1_SET_MIX_L2_GATE").recipe_weights() == CE.MIX_WEIGHTS
    with pytest.raises(ValueError):
        CE.CellConfig("R2", "MEAN", "GAUSS", "L0", "CONCAT")


def test_all_96_cells_forward_finite(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    inp = AD.adapt_mh_v2(views[1], "R1")
    for cfg in CE.all_cells(**SMALL):
        torch.manual_seed(0)
        m = MO.MHGuardP8J1(cfg, dim=8).eval()
        out = m(inp)
        assert out.z.shape == (3, 8) and torch.isfinite(out.z).all() and torch.allclose(out.z.norm(dim=1), torch.ones(3), atol=1e-5)
        assert (out.p is not None) == (cfg.objective == "L2") and (out.gate is not None) == (cfg.fusion == "GATE")
        assert (m.film is not None) == (cfg.relation == "R1") and (m.pool_self.rho is not None) == (cfg.pooling == "SET")


def test_set_pooling_stats_and_gate_weights(tmp_path):
    phi = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]], [[5.0, 6.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0]] * 3])
    mask = torch.tensor([[True, True, False], [True, False, False], [False, False, False]])
    mean, mx, var, avail = MO._masked_stats(phi, mask)
    assert torch.allclose(mean[0], torch.tensor([2.0, 3.0])) and torch.allclose(mx[0], torch.tensor([3.0, 4.0])) and torch.allclose(var[0], torch.tensor([1.0, 1.0]))
    assert torch.equal(var[1], torch.zeros(2)) and avail.tolist() == [True, True, False] and torch.equal(mean[2], torch.zeros(2))
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    cfg = CE.CellConfig("R0", "SET", "GAUSS", "L0", "GATE", **SMALL)
    m = MO.MHGuardP8J1(cfg, dim=8).eval()
    out = m(AD.adapt_mh_v2(views[0], "R0"))
    g = out.gate
    assert torch.allclose(g.sum(dim=1), torch.ones(3), atol=1e-5) and bool((g[out.view_mask] >= 0.1 - 1e-6).all()) and bool((g[~out.view_mask] == 0).all())
    # unscorable actor (no history) in DEFAULT: self view missing, global still available
    _, vd, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="UD")
    outd = m(AD.adapt_mh_v2(vd[1], "R0"))
    assert outd.view_mask[2].tolist() == [False, False, True, True] and not outd.scorable[2]


def test_r1_identity_init_is_role_blind_and_r0_never_reads_roles(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    inp = AD.adapt_mh_v2(views[1], "R1")
    torch.manual_seed(1)
    m = MO.MHGuardP8J1(CE.CellConfig("R1", "MEAN", "GAUSS", "L0", "CONCAT", **SMALL), dim=8).eval()
    from dataclasses import replace
    perm = replace(inp, sender_role_index=(inp.sender_role_index + 1) % 5, receiver_role_index=(inp.receiver_role_index + 2) % 5)
    assert torch.allclose(m(inp).z, m(perm).z, atol=1e-6)
    with torch.no_grad():
        m.film.mlp[-1].weight.fill_(0.1)
    assert not torch.allclose(m(inp).z, m(perm).z, atol=1e-6)
    m0 = MO.MHGuardP8J1(CE.CellConfig("R0", "MEAN", "GAUSS", "L0", "CONCAT", **SMALL), dim=8).eval()
    assert torch.allclose(m0(inp).z, m0(perm).z)


def test_corruption_recipes(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    v = views[1]
    gen = torch.Generator().manual_seed(3)
    vg, rg = CO.corrupt_view(v, "GAUSS", gen, alpha=0.3, n_targets=1)
    assert rg.targets and not rg.no_op and not rg.weak
    changed = torch.tensor(rg.changed_sources)
    assert bool((v.source_author_index[changed] == rg.targets[0]).all())
    assert torch.allclose(vg.source_embedding_unit[changed].norm(dim=1), v.source_embedding_unit[changed].norm(dim=1), atol=1e-5)
    untouched = torch.ones(v.n_sources, dtype=torch.bool)
    untouched[changed] = False
    assert torch.equal(vg.source_embedding_unit[untouched], v.source_embedding_unit[untouched])
    vr, rr = CO.corrupt_view(v, "ROLE", gen, alpha=0.3, n_targets=1)
    assert not rr.no_op and rr.params["lambda"] in CO.LAMBDAS and not rr.weak
    vc, rc = CO.corrupt_view(v, "CONTEXT", gen, alpha=0.3, n_targets=1, donor_pool=CO.DonorPool.from_views(views))
    assert rc.weak and (rc.no_op or rc.changed_sources)
    vgp, rgp = CO.corrupt_view(v, "GROUP", gen, alpha=0.3, n_targets=2)
    assert rgp.weak and not rgp.no_op and set(rgp.targets) <= set(rgp.candidates)
    # PAIR: DEFAULT has A->B [U1] and A->C [U1] (overlapping) -> no-op, not positive
    _, vd, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="UD")
    vp, rp = CO.corrupt_view(vd[0], "PAIR", torch.Generator().manual_seed(0), alpha=0.3, n_targets=3, pair_mode="ONE_SOURCE")   # superseded V2 swap (v6 default = SELECTIVE_RECEIVER_ROLE)
    assert rp.no_op and rp.targets == () and rp.weak
    # PAIR eligible: A->B [U1], A->C [U8], receiver roles LOCK vs FETCH
    _, vpair, src = build_views(tmp_path, PAIR_SCRIPT, name="UP")
    vq, rq = CO.corrupt_view(vpair[0], "PAIR", torch.Generator().manual_seed(0), alpha=0.3, n_targets=3, pair_mode="ONE_SOURCE")
    assert not rq.no_op and rq.targets == (0,) and set(rq.changed_sources) == {src["U1"], src["U8"]}
    before, after = vpair[0].arc_history_source_indices.bags(), vq.arc_history_source_indices.bags()
    assert [len(b) for b in before] == [len(b) for b in after] and torch.equal(vq.source_embedding_unit, vpair[0].source_embedding_unit)
    mi_b, mi_a = AD.adapt_mh_v2(vpair[0], "R0"), AD.adapt_mh_v2(vq, "R0")
    assert torch.equal(mi_b.outgoing_receiver_role_counts, mi_a.outgoing_receiver_role_counts)
    assert not torch.equal(mi_b.arc_source_values, mi_a.arc_source_values)
    counts = {r: 0 for r in CO.RECIPES}
    g2 = torch.Generator().manual_seed(9)
    for _ in range(200):
        counts[CO.draw_recipe(CE.MIX_WEIGHTS, g2)] += 1
    assert counts["PAIR"] > counts["CONTEXT"] and all(counts[r] > 0 for r in CE.MIX_WEIGHTS)   # recipes outside the mixture (TASK/COORD, study-only until ratified) draw 0


@pytest.mark.parametrize("objective", ["L0", "L1", "L2"])
def test_losses_and_skip_rule(tmp_path, objective):
    _, v1, _ = build_views(tmp_path, RICH_SCRIPT, name="U1")
    _, v2, _ = build_views(tmp_path, PAIR_SCRIPT, name="U2")
    cfg = CE.CellConfig("R1", "SET", "MIX", objective, "GATE", **SMALL)
    torch.manual_seed(0)
    m = MO.MHGuardP8J1(cfg, dim=8).train()
    gen = torch.Generator().manual_seed(1)
    items = []
    for v in (v1[0], v2[0]):
        vc, rec = CO.corrupt_view(v, "GAUSS", gen, alpha=0.3, n_targets=1)
        ci, ki = AD.adapt_mh_v2(v, "R1"), AD.adapt_mh_v2(vc, "R1")
        items.append(LO.BatchItem(m(ci), m(ki), rec, ci.actor_role_index))
    loss, rep = LO.p8j1_loss(cfg, items, tau=0.1)
    assert torch.isfinite(loss) and rep["n_contributing"] > 0 and not rep["skip_update"] and rep["n_corrupted_targets"] == 2
    loss.backward()
    assert all(p.grad is not None for n, p in m.named_parameters() if not n.startswith("projector") or objective == "L2")
    if objective in ("L1", "L2"):
        assert rep["n_rank_terms"] == 2
    if objective == "L2":
        assert rep["n_geometry_pairs"] > 0 and m.projector.weight.grad is not None
    # weak recipe -> confidence .35 in the rank term only
    wk = torch.tensor([1.0]); z = torch.tensor([[1.0, 0.0]]); zr = torch.tensor([[0.0, 1.0]])
    strong, _ = LO.paired_rank(z, zr, torch.tensor([1.0]), 0.15)
    assert strong.item() == 0.0                                         # d = .5 > margin
    close = torch.tensor([[0.99, 0.141]])
    l1, _ = LO.paired_rank(close, z, torch.tensor([1.0]), 0.15)
    l35, _ = LO.paired_rank(close, z, torch.tensor([0.35]), 0.15)
    assert l1 > 0 and abs(l35.item() - 0.35 * l1.item()) < 1e-6
    # single view with three distinct roles: no strict positive -> skip
    single = [items[0]]
    _, rep1 = LO.p8j1_loss(cfg, single, tau=0.1)
    assert rep1["n_contributing"] == 0 and rep1["skip_update"] is True
