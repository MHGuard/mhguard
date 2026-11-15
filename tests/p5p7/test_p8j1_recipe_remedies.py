"""Recipe-visibility remedies (engineering study 2026-09-17): the study-only flags must leave the ratified v5 objective
untouched by default, and each alternative must do exactly what its name says."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import losses as LO  # noqa: E402
from mhguard.p8j1.driver import NumericConfig  # noqa: E402


def test_defaults_are_the_ratified_v6_values():
    c = CE.cell_from_id("P8J1_R1_SET_MIX_L2_GATE")
    assert (c.rank_distance, c.corrupt_positives) == ("HALF_COS", "NONE")
    n = NumericConfig(lr=3e-4, weight_decay=1e-4, batch=32, tau=0.1, alpha=0.5, patience=6, epochs_max=200)
    assert (n.rank_distance, n.corrupt_positives, n.pair_mode, n.group_source_fraction, n.corruption_definition) == ("HALF_COS", "NONE", "SELECTIVE_RECEIVER_ROLE", 1.0, "V3_NEGATIVE_ONLY_SELECTIVE_20260917")
    from mhguard.p8j1 import portfolios as PF
    assert {k: PF.FIXED_BY_DOCUMENT[k] for k in ("corrupt_positives", "pair_mode", "group_source_fraction", "corruption_definition")} == \
        {"corrupt_positives": "NONE", "pair_mode": "SELECTIVE_RECEIVER_ROLE", "group_source_fraction": 1.0, "corruption_definition": "V3_NEGATIVE_ONLY_SELECTIVE_20260917"}
    assert all(k in PF.SCIENTIFIC_CONSTANT_KEYS for k in ("corrupt_positives", "pair_mode", "group_source_fraction"))
    try:
        CE.cell_from_id("P8J1_R1_SET_MIX_L2_GATE", rank_distance="ANGLE")
        raise AssertionError("unregistered rank distance accepted")
    except ValueError:
        pass


def test_euclid_rank_gradient_does_not_vanish_at_zero_displacement():
    torch.manual_seed(0)
    g_clean = torch.randn(16, 32)
    g_corr = (g_clean + 1e-3 * torch.randn(16, 32)).requires_grad_(True)          # corrupted copy sits on its twin (cos ≈ 1)
    w = torch.ones(16)
    l_hc, _ = LO.paired_rank(g_corr, F.normalize(g_clean, dim=-1), w, 0.15, "HALF_COS")
    (gh,) = torch.autograd.grad(l_hc, g_corr)
    l_eu, _ = LO.paired_rank(g_corr, F.normalize(g_clean, dim=-1), w, 0.15, "EUCLID")
    (ge,) = torch.autograd.grad(l_eu, g_corr)
    assert float(l_hc) < 0.151 and float(l_eu) <= 2 * 0.15 ** 0.5 + 1e-6
    assert ge.norm() > 20 * gh.norm(), (float(ge.norm()), float(gh.norm()))
    # same geometric margin: the EUCLID hinge switches off exactly where the HALF_COS hinge does
    far = F.normalize(torch.randn(16, 32), dim=-1)
    d_hc = LO.half_cos_distance(far, F.normalize(g_clean, dim=-1)); d_eu = LO.euclid_unit_distance(far, F.normalize(g_clean, dim=-1))
    assert torch.allclose(d_eu, 2 * d_hc.sqrt(), atol=1e-5)


def _items(cfg, n_graphs=3, n_actors=6, targets=(1, 3)):
    torch.manual_seed(1)
    from mhguard.p8j1.corruption import CorruptionRecord
    from mhguard.p8j1.model import ModelOutput
    items = []
    for _ in range(n_graphs):
        z = F.normalize(torch.randn(n_actors, 8), dim=-1); zk = F.normalize(z + 0.3 * torch.randn(n_actors, 8), dim=-1)
        sc = torch.ones(n_actors, dtype=torch.bool); u = F.normalize(torch.randn(n_actors, 4), dim=-1)
        mk = lambda zz: ModelOutput(zz, None, sc, torch.ones(n_actors, 4, dtype=torch.bool), None, u, {})
        items.append(LO.BatchItem(mk(z), mk(zk), CorruptionRecord("GAUSS", targets, targets, changed_sources=(0,)), torch.tensor([0, 1, 0, 1, 2, 2])))
    return items


def test_negative_only_corrupted_class_excludes_corrupted_anchors_only():
    base = CE.cell_from_id("P8J1_R1_SET_GAUSS_L0_GATE", corrupt_positives="CLASS")        # superseded v5 pseudo class
    _, rep_class = LO.p8j1_loss(base, _items(base), 0.1)
    assert rep_class["n_excluded_empty_positive"] == 0 and rep_class["n_corrupted_targets"] == 6
    none = CE.cell_from_id("P8J1_R1_SET_GAUSS_L0_GATE")                                     # v6 default
    _, rep_none = LO.p8j1_loss(none, _items(none), 0.1)
    assert rep_none["n_excluded_empty_positive"] == 6 and rep_none["n_contributing"] == 18 and not rep_none["skip_update"]


def test_pair_all_nonoverlapping_exchanges_whole_bag_parts(tmp_path):
    import copy
    from mhguard.p8j1 import corruption as CO
    from tests.p5p7.fixtures import A, B, DEFAULT_SCRIPT
    from tests.p5p7.test_view_v2 import build_views
    script = copy.deepcopy(DEFAULT_SCRIPT)          # A -> B carries U1, U6; A -> C carries U8, U9 (two non-overlapping sources per arc)
    script["rounds"][0]["sessions"][0]["messages"] = [("D1", "U1", A, "initial"), ("D2", "U2", B, "reply"), ("D6", "U6", A, "reply")]
    script["rounds"][0]["sessions"][1]["messages"] = [("D3", "U8", A, "initial"), ("D7", "U9", A, "reply")]
    _, views, src = build_views(tmp_path, script, name="UPAIR2")
    v = views[0]
    gen = torch.Generator().manual_seed(3)
    vc, rec = CO.corrupt_view(v, "PAIR", gen, alpha=0.2, n_targets=3, pair_mode="ALL_NONOVERLAPPING")
    assert rec.effective and rec.targets == (0,) and rec.params["pair_mode"] == "ALL_NONOVERLAPPING"
    (a, b), = rec.swapped_arcs
    old, new = v.arc_history_source_indices.bags(), vc.arc_history_source_indices.bags()
    assert set(old[a]) == {src["U1"], src["U6"]} and set(old[b]) == {src["U8"], src["U9"]} or set(old[b]) == {src["U1"], src["U6"]}
    assert set(new[a]) == set(old[b]) and set(new[b]) == set(old[a])                  # the whole non-overlapping parts changed hands
    assert len(old[a]) == len(new[a]) and len(old[b]) == len(new[b])                 # arc lengths unchanged
    assert set(rec.changed_sources) == set(old[a]) | set(old[b]) and torch.equal(vc.source_embedding_unit, v.source_embedding_unit)
    v1, r1 = CO.corrupt_view(v, "PAIR", torch.Generator().manual_seed(3), alpha=0.2, n_targets=3, pair_mode="ONE_SOURCE")   # the superseded V2 swap still swaps exactly one source
    n1 = v1.arc_history_source_indices.bags()
    assert r1.effective and len(set(old[a]) ^ set(n1[a])) == 2 and r1.params["pair_mode"] == "ONE_SOURCE"


def test_pair_selective_receiver_role_mixes_only_one_receiver_roles_sources(tmp_path):
    import copy
    from mhguard.p8j1 import corruption as CO
    from tests.p5p7.fixtures import A, B, DEFAULT_SCRIPT
    from tests.p5p7.test_view_v2 import build_views
    script = copy.deepcopy(DEFAULT_SCRIPT)          # A -> B carries U1, U6; A -> C carries U8, U9; B and C have different public roles
    script["rounds"][0]["sessions"][0]["messages"] = [("D1", "U1", A, "initial"), ("D2", "U2", B, "reply"), ("D6", "U6", A, "reply")]
    script["rounds"][0]["sessions"][1]["messages"] = [("D3", "U8", A, "initial"), ("D7", "U9", A, "reply")]
    _, views, src = build_views(tmp_path, script, name="USEL")
    _, other, _ = build_views(tmp_path, script, name="USEL_DONOR")        # a second unit: same-role donor rows for A come from here
    v = views[0]
    pool = CO.DonorPool.from_views([other[0]])
    gen = torch.Generator().manual_seed(5)
    vc, rec = CO.corrupt_view(v, "PAIR", gen, alpha=0.2, n_targets=3, donor_pool=pool, pair_mode="SELECTIVE_RECEIVER_ROLE")   # all three actors drawn; only A has two receiver roles
    assert rec.effective and rec.targets == (0,) and rec.weak and rec.params["pair_mode"] == "SELECTIVE_RECEIVER_ROLE"
    role = v.actor_public_role_index; rx = int(rec.params["receiver_role_by_target"][str(rec.targets[0])])
    to_b, to_c = {src["U1"], src["U6"]}, {src["U8"], src["U9"]}
    expected = to_b if int(role[1]) == rx else to_c
    assert set(rec.changed_sources) == expected                                 # exactly the sources delivered to the chosen receiver role
    changed = torch.tensor(sorted(expected)); untouched = torch.ones(v.n_sources, dtype=torch.bool); untouched[changed] = False
    assert torch.equal(vc.source_embedding_unit[untouched], v.source_embedding_unit[untouched])
    assert not torch.equal(vc.source_embedding_unit[changed], v.source_embedding_unit[changed])
    assert torch.allclose(vc.source_embedding_unit[changed].norm(dim=-1), v.source_embedding_unit[changed].norm(dim=-1), atol=1e-5)
    assert vc.arc_history_source_indices.bags() == v.arc_history_source_indices.bags() and rec.swapped_arcs == ()
    # no donor pool and no same-role peer in the graph -> no-op, never a positive
    _, rn = CO.corrupt_view(v, "PAIR", torch.Generator().manual_seed(5), alpha=0.2, n_targets=3, pair_mode="SELECTIVE_RECEIVER_ROLE")
    assert rn.no_op and rn.targets == ()


def test_group_fraction_override_touches_all_rows_when_one(tmp_path):
    from mhguard.p8j1 import corruption as CO
    from tests.p5p7.fixtures import DEFAULT_SCRIPT
    from tests.p5p7.test_view_v2 import build_views
    _, views, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="UGRP")
    v = views[-1]
    author = v.source_author_index
    vc, rec = CO.corrupt_view(v, "GROUP", torch.Generator().manual_seed(2), alpha=0.3, n_targets=2, fraction=0.5, group_fraction=1.0)
    rows_all = set(int(i) for t in rec.targets for i in (author == t).nonzero(as_tuple=True)[0].tolist())
    assert rec.effective and set(rec.changed_sources) == rows_all and rec.params["fraction"] == 1.0
    _, rec_ctx = CO.corrupt_view(v, "CONTEXT", torch.Generator().manual_seed(2), alpha=0.3, n_targets=2, fraction=0.5, group_fraction=1.0, donor_pool=CO.DonorPool.from_views(views))
    assert rec_ctx.no_op or rec_ctx.params["fraction"] == 0.5                  # the GROUP-specific share never leaks into CONTEXT
