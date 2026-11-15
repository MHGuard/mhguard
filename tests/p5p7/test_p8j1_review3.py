"""Regression tests for the 2026-09-14 independent review (F01-F10): native BlindGuard score in the evaluator, comparator
eligibility / replicate / namespace rules, expected-fit manifest, table identity, G no-clip, acting axes, ablation
applicability, one-step training parity."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mhguard.p8j1 import ablations as AB  # noqa: E402
from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import comparators as CP  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402
from mhguard.p8j1 import parity as PA  # noqa: E402
from mhguard.p8j1 import portfolios as PF  # noqa: E402
from mhguard.p8j1 import selector as SL  # noqa: E402
from mhguard.p8j1 import stages as ST  # noqa: E402
from mhguard.p8j1.orchestrate import _expected_candidates  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2.models_v2 import BlindGuardPatchedPort  # noqa: E402
from mhguard.view_v2.scoring import score_bg  # noqa: E402

from .fixtures import RICH_SCRIPT  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

FAM = SL.FAMILIES


def _srow(cid, pid, sid, mode, reps, tpr, fpr=0.02, ap=0.5, cov=1.0, ns="P8J1", complete=True, **extra):
    return {"candidate_id": cid, "architecture_id": cid.split("|EXT:")[0], "numeric_portfolio_id": pid, "scorer_id": sid, "scoring_mode": mode,
            "n_replicates": len(reps), "replicate_ids": list(reps), "replicates_complete": complete, "pending_reason": None,
            "tpr": {f: t for f, t in zip(FAM, tpr)}, "tpr_defined": {f: True for f in FAM}, "macro_ap": ap, "clean_role_macro_fpr": fpr,
            "per_role_fpr": {"INSERT": (fpr, True)}, "coverage_overall": cov, "coverage_per_family": {f: cov for f in FAM},
            "seed_dispersion": 0.01, "latency": 0.1, "namespace": ns, **extra}


def _mrow(cid, pid, rep, sid, mode, tpr, ns, fpr=0.02, ap=0.5, stage="BASELINE"):
    sel = {"tpr": {f: t for f, t in zip(FAM, tpr)}, "tpr_defined": {f: True for f in FAM}, "tpr_conditional_on_scorable": {f: t for f, t in zip(FAM, tpr)},
           "macro_ap": ap, "clean_role_macro_fpr": fpr, "per_role_fpr": {"INSERT": (fpr, True)}, "coverage_overall": 1.0, "coverage_per_family": {f: 1.0 for f in FAM}}
    return {"candidate_id": cid, "architecture_id": cid.split("|EXT:")[0], "numeric_portfolio_id": pid, "replicate_id": rep, "scorer_id": sid, "scoring_mode": mode,
            "namespace": ns, "selector_row": sel, "latency": 0.1, "stage": stage}


# ---------------------------------------------------------------------------------------------------- F02 / F03: comparator selection
def test_baseline_selection_uses_mh_eligibility_and_replicate_rules():
    good = _srow("NATIVE_BLINDGUARD", "C01", "BG_EQ7_CONTEXTUAL", "SEM", [0, 1, 2], [0.6, 0.7, 0.65, 0.65], fpr=0.03, ns="COMPARATOR")
    bad = _srow("NATIVE_BLINDGUARD", "C02", "BG_EQ7_CONTEXTUAL", "SEM", [0, 1, 2], [0.95, 0.95, 0.95, 0.95], fpr=0.50, ns="COMPARATOR")
    bad["per_role_fpr"] = {"INSERT": (0.5, True)}
    sel = SL.select_baselines([good, bad])
    assert sel["outcome"] == "SELECTED" and sel["best_config_by_family"]["NATIVE_BLINDGUARD"]["config_id"] == "C01"   # T03: the high-FPR config never wins
    only_bad = SL.select_baselines([bad])
    assert only_bad["outcome"] == "NO_ELIGIBLE_BASELINE" and only_bad["no_eligible_families"] == ["NATIVE_BLINDGUARD"]
    assert only_bad["best_effort_ineligible"]["NATIVE_BLINDGUARD"]["status"] == "BEST_EFFORT_INELIGIBLE_NOT_SELECTED"
    one_seed = _srow("NATIVE_G_SAFEGUARD", "C01", "GS_SIGMOID", "SEM", [0], [0.6, 0.6, 0.6, 0.6], ns="COMPARATOR", complete=False, pending_reason="have [0], missing [1, 2]")
    assert SL.select_baselines([one_seed])["outcome"] == "PENDING"                                                    # T04: one seed is not a selection
    with pytest.raises(PermissionError):
        SL.select_baselines([good, _srow("P8J1_R0_MEAN_GAUSS_L0_CONCAT", "BASE", "KNN10", "SEM", [0, 1], [0.5] * 4)])   # namespaces never mix
    with pytest.raises(PermissionError):
        SL.retain_eight([good])
    assert SL.REQUIRED_REPLICATES["BASELINE"] == (0, 1, 2) and SL.REQUIRED_REPLICATES["BASELINE_SEED"] == (0, 1, 2, 3, 4)


def test_namespace_from_identity_and_order_invariance():
    exp = [{"candidate_id": "NATIVE_BLINDGUARD", "architecture_id": "NATIVE_BLINDGUARD", "numeric_portfolio_id": "C01", "replicate_id": r, "namespace": "COMPARATOR"} for r in range(5)]
    search = [_mrow("NATIVE_BLINDGUARD", "C01", r, "BG_EQ7_CONTEXTUAL", "SEM", [0.6] * 4, "COMPARATOR", stage="BASELINE") for r in (0, 1, 2)]
    expansion = [_mrow("NATIVE_BLINDGUARD", "C01", r, "BG_EQ7_CONTEXTUAL", "SEM", [0.6] * 4, "COMPARATOR", stage="BASELINE_SEED") for r in (3, 4)]
    a = OO.aggregate_replicates(search + expansion, expected=exp); b = OO.aggregate_replicates(expansion + search, expected=exp)
    assert a == b and a[0]["namespace"] == "COMPARATOR" and a[0]["replicates_complete"] is True and a[0]["replicate_ids"] == [0, 1, 2, 3, 4]   # T05
    mixed = copy.deepcopy(expansion); mixed[0]["namespace"] = "P8J1"
    with pytest.raises(ValueError, match="different namespaces"):
        OO.aggregate_replicates(search + mixed)
    sched_row = {"candidate_id": "NATIVE_BLINDGUARD", "architecture_id": "NATIVE_BLINDGUARD", "numeric_portfolio_id": "C01", "replicate_id": 3, "baseline_family": "NATIVE_BLINDGUARD", "fit_id": "x"}
    assert _expected_candidates(sched_row) == ["NATIVE_BLINDGUARD", "NATIVE_BLINDGUARD|EXT:FLOW", "NATIVE_BLINDGUARD|EXT:ROLE_BANK"]


# ---------------------------------------------------------------------------------------------------- F04: expected-fit manifest
def test_whole_missing_configuration_stays_pending_and_exclusions_are_typed():
    exp = [{"candidate_id": c, "architecture_id": c, "numeric_portfolio_id": "BASE", "replicate_id": r, "namespace": "P8J1"} for c in ("A", "B") for r in (0, 1)]
    rows = [_mrow("A", "BASE", r, "KNN10", "SEM", [0.6] * 4, "P8J1", stage="P8_1_CORE") for r in (0, 1)]
    agg = OO.aggregate_replicates(rows, required_replicates=(0, 1), expected=exp)
    assert {r["candidate_id"] for r in agg} == {"A", "B"}                                                          # T02: B is visible
    b = next(r for r in agg if r["candidate_id"] == "B")
    assert b["placeholder"] and b["replicates_complete"] is False and "NO_COMPLETED_REPLICATE" in b["pending_reason"]
    assert SL.retain_eight(agg)["outcome"] == "PENDING"
    exc = [{"candidate_id": "B", "numeric_portfolio_id": "BASE", "replicate_id": 0, "reason": "NONFINITE_LOSS"}, {"candidate_id": "B", "numeric_portfolio_id": "BASE", "replicate_id": 1, "reason": "OOM"}]
    agg2 = OO.aggregate_replicates(rows, required_replicates=(0, 1), expected=exp, excluded=exc)
    b2 = next(r for r in agg2 if r["candidate_id"] == "B")
    assert b2["replicates_complete"] is True and b2["technically_excluded_replicates"] == [0, 1]
    e = SL.eligible(b2); assert not e["eligible"] and any(x.startswith("REPLICATES_TECHNICALLY_EXCLUDED") for x in e["reasons"])
    step = SL.retain_eight(agg2)
    assert step["outcome"] == "RETAINED" and step["retained"] == ["A"]                                            # excluded, recorded, not forced
    part = OO.aggregate_replicates(rows[:1], required_replicates=(0, 1), expected=exp[:2])
    assert part[0]["replicates_complete"] is False and "missing [1]" in part[0]["pending_reason"]


# ---------------------------------------------------------------------------------------------------- F05: table identity
def test_comparator_table_keeps_configuration_identity():
    rows = [_mrow("NATIVE_BLINDGUARD", "C01", r, "BG_EQ7_CONTEXTUAL", "SEM", [0.6] * 4, "COMPARATOR", stage="BASELINE") for r in (0, 1, 2)]
    rows += [_mrow("NATIVE_BLINDGUARD", "C01", r, "BG_EQ7_CONTEXTUAL", "SEM", [0.6] * 4, "COMPARATOR", stage="BASELINE_SEED") for r in (3, 4)]
    rows += [_mrow("NATIVE_BLINDGUARD", "C02", r, "BG_EQ7_CONTEXTUAL", "SEM", [0.5] * 4, "COMPARATOR", stage="BASELINE") for r in (0, 1, 2)]
    rows += [_mrow("NATIVE_BLINDGUARD|EXT:ROLE_BANK", "C01", r, "KNN10", "DUAL", [0.7] * 4, "COMPARATOR", stage="BASELINE") for r in (0, 1, 2)]
    rows += [_mrow("CLEAN_TFIDF_NOVELTY", "UNBOUND", 0, "DOCUMENT", "SEM", [0.3] * 4, "COMPARATOR", stage=None)]
    t = CP.comparator_table(rows, selected=[("NATIVE_BLINDGUARD", "C01")], required_replicates={"NATIVE_BLINDGUARD": (0, 1, 2, 3, 4)})
    ids = {(r["method_id"], r["method_variant"], r["numeric_config_id"], r["raw_scorer_id"], r["scoring_mode"]) for r in t["rows"]}
    assert len(ids) == len(t["rows"]) == 4                                                                        # T06: every line is identifiable
    main = {(r["method_id"], r["numeric_config_id"]) for r in t["main_rows"]}
    assert main == {("NATIVE_BLINDGUARD", "C01"), ("CLEAN_TFIDF_NOVELTY", "UNBOUND")}
    r01 = next(r for r in t["rows"] if r["numeric_config_id"] == "C01" and r["method_variant"] == "NATIVE_PRIMARY")
    assert r01["native_score"] and r01["seed_set_complete"] and r01["fit_stages"] == ["BASELINE", "BASELINE_SEED"] and r01["split_scope"].startswith("D_DEV")
    ext = next(r for r in t["rows"] if r["method_variant"] == "EXT:ROLE_BANK")
    assert ext["flow_extension"] and not ext["native_score"] and ext["seed_set_complete"] is False
    nn = next(r for r in t["rows"] if r["method_id"] == "CLEAN_TFIDF_NOVELTY")
    assert nn["fit_kind"] == "NO_FIT" and nn["method_variant"] == "NON_NEURAL" and nn["seed_set_complete"] is None


# ---------------------------------------------------------------------------------------------------- F01: native BlindGuard score path
def test_native_blindguard_rows_use_eq7_contextual_score_per_checkpoint(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT, name="BGN")
    torch.manual_seed(0)
    port = BlindGuardPatchedPort(dim=int(views[0].source_embedding_unit.shape[1]), hidden=16, out=8)
    recs = [score_bg(port, AD.adapt_bg_per_checkpoint_v2(v), v) for v in views]
    assert all(r.component_version.startswith("BG-PER-CHECKPOINT-V2") for r in recs) and len(recs) == len(views)
    # Eq.(7): s_i = -(sum_{j != i} cos(z_i, z_j)) / (N - 1), on the port's z of that checkpoint
    bg = AD.adapt_bg_per_checkpoint_v2(views[-1])
    with torch.no_grad():
        z = torch.nn.functional.normalize(port(bg.x_actor, BlindGuardPatchedPort.edge_index_from_adjacency(bg.adjacency_src_dst)), dim=-1)
    sim = z @ z.t(); n = z.shape[0]
    ref = (-((sim.sum(1) - sim.diagonal()) / max(n - 1, 1))).tolist()
    got = recs[-1].score
    assert all((abs(a - b) < 1e-5) for a, b, m in zip(got, ref, recs[-1].scorable_mask) if m)
    assert CP.NATIVE_SCORER_IDS["NATIVE_BLINDGUARD"] == "BG_EQ7_CONTEXTUAL"
    idn = CP.method_identity("NATIVE_BLINDGUARD", "BG_EQ7_CONTEXTUAL", "SEM"); assert idn["method_variant"] == "NATIVE_PRIMARY" and idn["native_score"]
    assert CP.method_identity("NATIVE_BLINDGUARD|EXT:FLOW", "BG_EQ7_CONTEXTUAL", "DUAL")["method_variant"] == "EXT:FLOW"
    assert CP.method_identity("NATIVE_BLINDGUARD|EXT:ROLE_BANK", "KNN10", "SEM")["method_variant"] == "EXT:ROLE_BANK"


# ---------------------------------------------------------------------------------------------------- F07: acting axes
def test_baseline_numeric_inactive_axis_is_detected():
    v1 = PF.load(REPO / "configs/phase2/p8/baseline_numeric.v1_20260914_superseded.json")
    ineff = PF.ineffective_configs(v1)
    assert [(x["family"], x["config_id"]) for x in ineff] == [("NATIVE_BLINDGUARD", "NATIVE_BLINDGUARD:C04")]      # hidden is inactive in the pinned type-0 path
    with pytest.raises(PF.PortfolioError, match="ineffective"):
        PF.validate_baseline(v1, require_ratified=False, require_effective=True)
    v2 = PF.load(REPO / "configs/phase2/p8/baseline_numeric.json")                                                  # ratified 2026-09-14: C04 = out 256
    assert PF.ineffective_configs(v2) == [] and PF.validate_baseline(v2, require_effective=True)["status"] == "RATIFIED"
    c04 = next(c for c in v2["families"]["NATIVE_BLINDGUARD"]["configs"] if c["config_id"].endswith("C04")); assert c04["out"] == 256 and c04["hidden"] == 1024


def test_blind_hidden_axis_has_no_gradient_in_pinned_path():
    torch.manual_seed(0)
    m = BlindGuardPatchedPort(dim=16, hidden=32, out=8)
    x = torch.randn(6, 16); ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]])
    z = m(x, ei); idx = torch.zeros(6, dtype=torch.long); idx[:2] = 1
    m.loss(z, idx, 0.3).backward()
    active = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert active == {"m.fc.weight", "m.fc.bias", "m.fc1.weight", "m.fc1.bias"}


# ---------------------------------------------------------------------------------------------------- F09: ablation applicability
def test_ablations_not_applicable_when_parent_lacks_component():
    weak = CE.cell_from_id("P8J1_R0_MEAN_GAUSS_L0_CONCAT")
    app = AB.applicability(weak)
    assert [a for a, v in app.items() if not v["applicable"]] == ["R1_TO_R0", "SET_TO_MEAN", "MIX_TO_GAUSS", "PAIR_REMOVED_RENORMALIZED", "RANKING_TERM_REMOVED", "GEOMETRY_TERM_REMOVED", "GATE_TO_CONCAT"]   # T08
    strong = CE.cell_from_id("P8J1_R1_SET_MIX_L2_GATE")
    assert all(v["applicable"] for v in AB.applicability(strong).values())
    sched = ST.ablation_schedule({"candidate_id": weak.candidate_id, "numeric_portfolio_id": "NP01", "numeric": None})
    assert sched["n_fits"] == 5 and sched["applicable"] == ["OUTGOING_READOUT_REMOVED"] and len(sched["not_applicable"]) == 7
    assert ST.ablation_schedule({"candidate_id": strong.candidate_id, "numeric_portfolio_id": "NP01", "numeric": None})["n_fits"] == 40


# ---------------------------------------------------------------------------------------------------- F06 / F08: G no-clip and one-step parity
def test_g_gradient_is_not_clipped_by_default_and_one_step_parity_holds():
    from mhguard.p8j1.gs_fit import GSJob
    assert GSJob.__dataclass_fields__["grad_clip_norm"].default is None
    g = PA.gs_one_step_training_parity(dim=16, hidden=16, heads=2, layers=1, n=6)
    assert g["status"] == "PASS" and g["optimizer"]["clipping"] is None
    b = PA.bg_one_step_training_parity(dim=16, hidden=32, out=8, n=6)
    assert b["status"] == "PASS" and b["corruption_index_identical"] and set(b["active_parameters"]) == {"fc.weight", "fc.bias", "fc1.weight", "fc1.bias"}
    assert b["known_difference_two_graph_batch"]["ours_mean_of_per_graph_losses"] != b["known_difference_two_graph_batch"]["native_single_concatenated_graph"]


# ---------------------------------------------------------------------------------------------------- recipe definition V2 (2026-09-17)
def test_v2_recipes_are_coherent_per_target_actor(tmp_path):
    from mhguard.p8j1 import corruption as CO
    _, views, _ = build_views(tmp_path, RICH_SCRIPT, name="V2R")
    v = views[-1]; X = v.source_embedding_unit; author = v.source_author_index
    g = torch.Generator().manual_seed(0)
    vc, rec = CO.corrupt_view(v, "GAUSS", g, alpha=0.5, n_targets=2)
    assert rec.effective and rec.params["definition"] == CO.CORRUPTION_DEFINITION and rec.params["gauss_mode"] == "ONE_DIRECTION_PER_TARGET_ACTOR"
    for a in rec.targets:                                                                   # every changed row of one target moved along ONE shared direction
        rows = [r for r in rec.changed_sources if int(author[r]) == a]
        if len(rows) >= 2:
            deltas = torch.stack([vc.source_embedding_unit[r] - X[r] for r in rows])
            dn = torch.nn.functional.normalize(deltas, dim=-1); sims = dn @ dn.t()
            assert float(sims.min()) > 0.5                                                 # renormalisation bends the displacement a little; independent rows would be ~0
    pool = CO.DonorPool.from_views(views)
    vr, rr = CO.corrupt_view(v, "ROLE", torch.Generator().manual_seed(1), alpha=0.5, n_targets=1, donor_pool=pool)
    if rr.effective:
        assert rr.params["donor_mode"] == "ONE_DONOR_PER_TARGET_ACTOR"
        rows = list(rr.changed_sources); lam = rr.params["lambda"]
        # one donor d for all rows of the target: (x' * ||x'|| ... ) -> the donor component is identical across rows: recover d from two rows and compare
        if len(rows) >= 2:
            d_est = []
            for r in rows[:3]:
                xn = vr.source_embedding_unit[r]; x = X[r]
                # x' ∝ (1-lam) x + lam d  ->  d ∝ x' - (1-lam) x / scale ; compare directions after removing x
                resid = xn - (xn @ x) * x; d_est.append(torch.nn.functional.normalize(resid, dim=0))
            sims = torch.stack(d_est) @ torch.stack(d_est).t()
            assert float(sims.min()) > 0.3
