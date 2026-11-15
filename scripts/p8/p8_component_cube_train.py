#!/usr/bin/env python
"""Component cube on the P8 benchmark (user order 2026-10-04): the two encoder x corruption cells that do not exist yet, trained on the same
D_fit clean binding, tasks, numeric and update cap as the ratified P8 fits (budget line COMPONENT_CUBE_STUDY: engineering, never counted,
never selection).  No provider call.
  BG_MIX      BlindGuard-patched encoder (NATIVE_BLINDGUARD, C02 numeric) trained with MH-Guard's MIX corruption recipes (alpha .35, the
              ratified MH magnitude) instead of its isotropic noise; native SupCon loss; scored later with Eq.7 and with the MH role bank.
  V1_BGNOISE  MH-Guard V1 residual encoder (ratified numeric) trained with BlindGuard-style noise only: MIX -> GAUSS ablation with
              recipe strength .8 (blind_native_corruption semantics, as in the PI-MMLU transfer line MH_V1_RES_BGNOISE)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import binding as BD, feature_cache as FC  # noqa: E402
from mhguard.p8j1.driver import COMPONENT_CUBE_BUDGET_LINE, FitData, FitJob, NumericConfig, fit_candidate  # noqa: E402
from mhguard.p8j1.seeds import seed_bundle  # noqa: E402

LINES = {
    "BG_MIX": dict(candidate_id="NATIVE_BLINDGUARD", baseline_family="NATIVE_BLINDGUARD", template="bg", numeric_overrides={"alpha": 0.35, "origin": "CUBE_BG_ENC_MH_MIX"},
                   family_params={"k_corrupt": 3, "strength": 0.8, "corruption": "MH_MIX"}, ablation=None, group="COMPARATOR"),
    "V1_BGNOISE": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"recipe_strength": {"GAUSS": 0.8}, "origin": "CUBE_V1_RES_BGNOISE"},
                       family_params={}, ablation="MIX_TO_GAUSS", group="MH"),
    # single-recipe lines (user order 2026-10-06, per-recipe contribution figure): the V1 residual encoder trained with ONE recipe
    # (mix_weights = {recipe: 1.0} on the MIX cell; the GAUSS-only line is the existing MIX_TO_GAUSS ablation). Everything else = V1.
    **{f"V1_ONLY_{r}": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {r: 1.0}, "origin": f"CUBE_V1_RES_ONLY_{r}"},
                             family_params={}, ablation=None, group="MH") for r in ("ROLE", "PAIR", "CONTEXT", "GROUP")},
    # Lambda-split study (user request 2026-10-14): the ROLE recipe with ONE mixing weight instead of {.2, .5, .8} — does the far copy (lam .8)
    # dominate learning and hide the subtle mixture (lam .2)?  Everything else = V1_ONLY_ROLE.
    **{f"V1_ROLE_LAM{int(l * 10):02d}": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 1.0}, "role_lambda": [l], "origin": f"CUBE_V1_RES_ROLE_LAMBDA_{l}"},
                                         family_params={}, ablation=None, group="MH") for l in (0.2, 0.5, 0.7, 0.8, 0.9, 1.0)},   # .7 added 2026-10-14 (round 4)
    "V1_ROLE_LAM0709": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 1.0}, "role_lambda": [0.7, 0.8, 0.9], "origin": "CUBE_V1_RES_ROLE_LAMBDA_0.7_0.8_0.9"}, family_params={}, ablation=None, group="MH"),
    "V1_MIX_LAM08_GAUSS": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 0.5, "GAUSS": 0.5}, "role_lambda": [0.8], "origin": "CUBE_V1_RES_MIX_ROLE_LAM08_GAUSS35"}, family_params={}, ablation=None, group="MH"),   # .9 / 1.0 added 2026-10-14 (round 3: lam .8 alone was best)
    # Corruption-design sweep (user request 2026-10-14): mixtures that keep the ROLE recipe's truth-exclusion / collusion gain and add the
    # other-role direction's role-confusion gain.  ROLEDIR / ROLEMEAN take their boundary alpha from --calibration; GAUSS = alpha .35 (x28).
    "V1_MIX_ROLE_ROLEDIR": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 0.5, "ROLEDIR": 0.5}, "origin": "CUBE_V1_RES_MIX_ROLE_ROLEDIR"}, family_params={}, ablation=None, group="MH", calib="ROLEDIR_alpha_at_role_median", calib_key=("recipe_strength", "ROLEDIR")),
    "V1_MIX_ROLE_GAUSS": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 0.5, "GAUSS": 0.5}, "origin": "CUBE_V1_RES_MIX_ROLE_GAUSS35"}, family_params={}, ablation=None, group="MH"),
    "V1_MIX_ROLEDIR_GAUSS": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLEDIR": 0.5, "GAUSS": 0.5}, "origin": "CUBE_V1_RES_MIX_ROLEDIR_GAUSS35"}, family_params={}, ablation=None, group="MH", calib="ROLEDIR_alpha_at_role_median", calib_key=("recipe_strength", "ROLEDIR")),
    "V1_MIX_ROLE_ROLEMEAN": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 0.5, "ROLEMEAN": 0.5}, "origin": "CUBE_V1_RES_MIX_ROLE_ROLEMEAN"}, family_params={}, ablation=None, group="MH", calib="ROLEMEAN_alpha_at_role_median", calib_key=("recipe_strength", "ROLEMEAN")),
    "V1_MIX_ROLE_ROLEDIR_GAUSS": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 1 / 3, "ROLEDIR": 1 / 3, "GAUSS": 1 / 3}, "origin": "CUBE_V1_RES_MIX_ROLE_ROLEDIR_GAUSS35"}, family_params={}, ablation=None, group="MH", calib="ROLEDIR_alpha_at_role_median", calib_key=("recipe_strength", "ROLEDIR")),
    # Round 3 (2026-10-14): the other-role direction placed where the lam .8 copies sit (median x2.1 of the threshold), alpha from BOUNDARY_ROLEDIR_FAR_CALIBRATION.json.
    "V1_BOUND_ROLEDIR_FAR": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLEDIR": 1.0}, "origin": "CUBE_V1_RES_BOUND_ROLEDIR_FAR"},
                                 family_params={}, ablation=None, group="MH", calib="ROLEDIR_alpha_at_lam08_median", calib_key=("recipe_strength", "ROLEDIR")),
    # MH corruption with the adopted mixing-weight set lambda in {.7, .8, .9} (user decision 2026-10-14/15): the corruption-dependent cube cells retrained.
    "BG_LAM0709": dict(candidate_id="NATIVE_BLINDGUARD", baseline_family="NATIVE_BLINDGUARD", template="bg", numeric_overrides={"alpha": 0.35, "mix_weights": {"ROLE": 1.0}, "role_lambda": [0.7, 0.8, 0.9], "origin": "CUBE_BG_ENC_MH_CORRUPTION_LAM0709"},
                       family_params={"k_corrupt": 3, "strength": 0.8, "corruption": "MH_MIX"}, ablation=None, group="COMPARATOR"),
    "V1_LAM0709_NORES": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 1.0}, "role_lambda": [0.7, 0.8, 0.9], "residual_input": "NONE", "origin": "CUBE_V1_LAM0709_NO_RESIDUAL_INPUT"},
                             family_params={}, ablation=None, group="MH"),
    "V1_LAM0709_R0": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 1.0}, "role_lambda": [0.7, 0.8, 0.9], "origin": "CUBE_V1_LAM0709_R1_TO_R0"},
                          family_params={}, ablation="R1_TO_R0", group="MH"),
    # Direction study re-based at the adopted MH corruption's copy position (lambda {.7,.8,.9}: median x2.06 of the clean threshold; 2026-10-15):
    # alphas from BOUNDARY_ALL_CALIBRATION_LAM0709.json (boundary_alpha_calibration.py with the LAM0709 template).
    **{f"V1_BOUND2_{r}": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {r: 1.0}, "origin": f"CUBE_V1_RES_BOUND2_{r}"},
                             family_params={}, ablation=None, group="MH", calib=f"{r}_alpha_at_role_median", calib_key=("recipe_strength", r)) for r in ("GAUSS", "ROLEDIR", "ANYDIR", "SAMEDIR", "COV", "SELFDIR", "ROLEMEAN", "BETWEEN")},
    # Boundary study (user approval 2026-10-08): is the corruption gain a matter of WHERE the synthetic rows sit?  Alphas come from
    # --calibration (boundary_alpha_calibration.py: same input-space position as the ROLE recipe, median x1.1 of the clean threshold).
    "V1_BOUND_GAUSS": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"GAUSS": 1.0}, "origin": "CUBE_V1_RES_BOUND_GAUSS"},
                           family_params={}, ablation=None, group="MH", calib="GAUSS_alpha_at_role_median", calib_key=("recipe_strength", "GAUSS")),
    "V1_BOUND_GAUSS_SPREAD": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"GAUSS": 1.0}, "origin": "CUBE_V1_RES_BOUND_GAUSS_SPREAD"},
                                  family_params={}, ablation=None, group="MH", calib="GAUSS_alpha_range_for_role_spread", calib_key=("recipe_strength", "GAUSS")),
    "V1_BOUND_ROLEDIR": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLEDIR": 1.0}, "origin": "CUBE_V1_RES_BOUND_ROLEDIR"},
                             family_params={}, ablation=None, group="MH", calib="ROLEDIR_alpha_at_role_median", calib_key=("recipe_strength", "ROLEDIR")),
    # Direction study (user approval 2026-10-09): same boundary magnitude (x1.17), different direction families; alphas from --calibration (BOUNDARY_DIRECTION_CALIBRATION.json).
    **{f"V1_BOUND_{r}": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {r: 1.0}, "origin": f"CUBE_V1_RES_BOUND_{r}"},
                            family_params={}, ablation=None, group="MH", calib=f"{r}_alpha_at_role_median", calib_key=("recipe_strength", r)) for r in ("ANYDIR", "SAMEDIR", "COV", "SELFDIR", "ROLEMEAN", "BETWEEN")},
    # MH corruption adopted (user decision 2026-10-10: the ROLE recipe is the main corruption, named "MH corruption"); cube / ablation cells
    # that need retraining with it: the BlindGuard encoder trained with MH corruption, and the two encoder-axis reductions.
    "BG_ROLE": dict(candidate_id="NATIVE_BLINDGUARD", baseline_family="NATIVE_BLINDGUARD", template="bg", numeric_overrides={"alpha": 0.35, "mix_weights": {"ROLE": 1.0}, "origin": "CUBE_BG_ENC_MH_CORRUPTION_ROLE"},
                    family_params={"k_corrupt": 3, "strength": 0.8, "corruption": "MH_MIX"}, ablation=None, group="COMPARATOR"),
    "V1_ROLE_NORES": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 1.0}, "residual_input": "NONE", "origin": "CUBE_V1_ROLE_NO_RESIDUAL_INPUT"},
                          family_params={}, ablation=None, group="MH"),
    "V1_ROLE_R0": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1", numeric_overrides={"mix_weights": {"ROLE": 1.0}, "origin": "CUBE_V1_ROLE_R1_TO_R0"},
                       family_params={}, ablation="R1_TO_R0", group="MH"),
    "V1_BOUND_ADAPTIVE": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", baseline_family=None, template="v1",
                              numeric_overrides={"mix_weights": {"GAUSS": 1.0}, "origin": "CUBE_V1_RES_BOUND_ADAPTIVE",
                                                 "adaptive_boundary": {"recipe": "GAUSS", "target_ratio": 1.1, "every": 5, "n_views": 240, "bank_fraction": 0.6667, "alpha_min": 0.01, "alpha_max": 0.8, "damping": 0.5, "quantile": 0.95}},
                              family_params={}, ablation=None, group="MH", calib="GAUSS_alpha_at_role_median", calib_key=("adaptive_boundary", "alpha0")),
}


def _task_of(u: str) -> int:
    return int(u.split("task")[1].split("_")[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binding", required=True); ap.add_argument("--bg-template", required=True, help="JOB_SPEC.json of the ratified NATIVE_BLINDGUARD C02 fit")
    ap.add_argument("--v1-template", required=True, help="JOB_SPEC.json of the V1_RES refinement fit"); ap.add_argument("--out", required=True)
    ap.add_argument("--line", required=True, choices=sorted(LINES)); ap.add_argument("--replicates", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--max-updates", type=int, default=6000)
    ap.add_argument("--calibration", default=None, help="BOUNDARY_ALPHA_CALIBRATION.json (required for the V1_BOUND_* lines)")
    a = ap.parse_args(argv)
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA)
    opt_units, mon_units = list(b["optimizer_unit_ids"]), list(b["monitor_unit_ids"])
    cache = Path(b["feature_cache_dir"]); views = {u: FC.load_unit_views(cache / f"{u}.pt") for u in opt_units + mon_units}
    data = FitData(views, {u: _task_of(u) for u in views}, optimizer_units=opt_units, monitor_units=mon_units)
    spec = LINES[a.line]
    tpl = json.loads(Path(a.bg_template if spec["template"] == "bg" else a.v1_template).read_text()); tpl = tpl.get("fields", tpl)
    numeric = dict(tpl["numeric"]); numeric.update(spec["numeric_overrides"])
    if spec.get("calib"):
        if not a.calibration: raise SystemExit(f"{a.line} needs --calibration")
        cal = json.loads(Path(a.calibration).read_text()); val = cal[spec["calib"]]; top, key = spec["calib_key"]
        numeric[top] = dict(numeric.get(top) or {}); numeric[top][key] = val
        numeric["origin"] = numeric["origin"] + f"|calib={Path(a.calibration).name}:{spec['calib']}"
        print(json.dumps({"line": a.line, "calibrated": {top: {key: val}}}), flush=True)
    for r in a.replicates:
        fit_id = f"{a.line}|P8_CUBE|r{r}"
        job = FitJob(fit_id=fit_id, candidate_id=spec["candidate_id"], stage="P8_CUBE", replicate_id=r, numeric=NumericConfig(**numeric),
                     seeds=seed_bundle("CUBE", "P8_CUBE", a.line, r), fit_tasks=list(tpl["fit_tasks"]), monitor_tasks=list(tpl["monitor_tasks"]), group=spec["group"],
                     budget_line=COMPONENT_CUBE_BUDGET_LINE, device=a.device, max_updates=a.max_updates, parent_experiment_id="MHGUARD_P8_COMPONENT_CUBE_V1",
                     input_dataset_versions={"binding": str(a.binding), "binding_digest": b.get("digest"), "template_job": str(a.bg_template if spec["template"] == "bg" else a.v1_template), "calibration": a.calibration},
                     ablation=spec["ablation"], baseline_family=spec["baseline_family"], purpose="ENGINEERING", family_params=dict(spec["family_params"]))
        out_dir = Path(a.out) / "fits" / f"{a.line}__r{r}"
        rec = fit_candidate(job, data, out_dir)
        fs = rec.get("fit_summary") or {}
        print(json.dumps({"fit": fit_id, "status": rec["status_and_attempts"]["status"], "updates": fs.get("updates"), "epochs": fs.get("epochs_run"), "stop": fs.get("stop_reason"),
                          "best_epoch": (rec.get("selected_checkpoint_and_model_artifact_uri") or {}).get("best_epoch"), "seconds": fs.get("seconds")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
