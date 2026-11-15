#!/usr/bin/env python
"""Train the BlindGuard-benchmark transfer lines with the unchanged P8J1 driver (2026-09-22, user order to run the experiment, PI-MMLU only).

Lines (budget line BG_TRANSFER_STUDY, purpose ENGINEERING, never counted, never selection):
  MH_V1_RES          MH-Guard as presented: P8J1_R1_MEAN_MIX_L0_CONCAT, V1 residual numeric (NP08 + residual_input HISTORY_MEAN, z 384);
                     MIX re-normalised for a role-less graph: GAUSS .30 / TASK .30 (stands in for ROLE: rows of an agent of ANOTHER graph)
                     / CONTEXT .25 / GROUP .15 (PAIR needs >= 2 receiver roles -> dropped).
  MH_V1_RES_BGNOISE  the same model trained with BlindGuard's own pseudo-anomaly: MIX -> GAUSS ablation, strength .8 (blind_native_corruption
                     semantics: one direction per target actor, 1-3 targets; BlindGuard corrupts exactly 3).
  BG_NATIVE          BlindGuard-patched port (BlindGuardPatchedPort, k=3, strength .8, SCL), numeric NATIVE_BLINDGUARD:C02 as ratified in P8.
Data: benign optimizer / monitor graphs only (SPLIT.json); attacked graphs never enter training."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1.driver import BG_TRANSFER_BUDGET_LINE, FitData, FitJob, NumericConfig, fit_candidate  # noqa: E402
from mhguard.p8j1.seeds import seed_bundle  # noqa: E402

V1_NUMERIC = {"lr": 0.0003, "weight_decay": 0.0001, "batch": 16, "tau": 0.1, "alpha": 0.35, "patience": 8, "epochs_max": 200, "eval_every": 5, "h": 512, "z": 384, "rank": 8, "dropout": 0.2,
              "optimizer": "AdamW", "scheduler": "COSINE_T_MAX_10_ETA_MIN_1E-5", "grad_clip_norm": None, "warmup_epochs": 0, "rank_margin": 0.15, "rank_weight": 8.7, "geometry_weight": 67.6,
              "context_view_dropout": 0.1, "role_lambda": [0.2, 0.5, 0.8], "weak_negative_confidence": 0.5, "context_group_source_fraction": 0.5, "group_strength_times_alpha": 1.0,
              "min_improvement_rel": 0.005, "corruption_definition": "V3_NEGATIVE_ONLY_SELECTIVE_20260917", "rank_distance": "HALF_COS", "corrupt_positives": "NONE",
              "pair_mode": "SELECTIVE_RECEIVER_ROLE", "group_source_fraction": 1.0, "residual_input": "HISTORY_MEAN", "sup_weight": 1.0, "preserve_weight": 0.0, "preserve_scope": "SAME_ROLE",
              "neg_weight": 0.0, "recipe_strength": None, "curriculum_start": 1.0, "curriculum_epochs": 0}
BG_MIX = {"GAUSS": 0.30, "TASK": 0.30, "CONTEXT": 0.25, "GROUP": 0.15}
BG_NUMERIC = {"lr": 1 / 3000, "weight_decay": 0.0002, "batch": 32, "tau": 0.3, "alpha": 0.0, "patience": 6, "epochs_max": 200, "eval_every": 5, "h": 1024, "z": 512, "rank": 8, "dropout": 0.0,
              "optimizer": "Adam", "scheduler": "COSINE_T_MAX_10_ETA_MIN_1E-5", "grad_clip_norm": None, "min_improvement_rel": 0.005}
LINES = {
    "MH_V1_RES": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", numeric=dict(V1_NUMERIC, origin="BG_TRANSFER_V1_RES", mix_weights=BG_MIX), group="MH"),
    "MH_V1_RES_BGNOISE": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", numeric=dict(V1_NUMERIC, origin="BG_TRANSFER_V1_RES_BGNOISE", mix_weights=BG_MIX, recipe_strength={"GAUSS": 0.8}), ablation="MIX_TO_GAUSS", group="MH"),
    "MH_V1_RES_TASK": dict(candidate_id="P8J1_R1_MEAN_MIX_L0_CONCAT", numeric=dict(V1_NUMERIC, origin="BG_TRANSFER_V1_RES_TASK_ONLY", mix_weights={"TASK": 1.0}), group="MH"),   # MH corruption in a role-less graph (2026-10-10): TASK = rows of an actor of ANOTHER graph stand in for "another role's utterance"
    "BG_NATIVE": dict(candidate_id="NATIVE_BLINDGUARD", numeric=dict(BG_NUMERIC, origin="BG_TRANSFER_NATIVE_BLINDGUARD_C02"), baseline_family="NATIVE_BLINDGUARD", family_params={"k_corrupt": 3, "strength": 0.8}, group="COMPARATOR"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="bg_transfer_v1/data (views/, LABELS.json, SPLIT.json)"); ap.add_argument("--out", required=True)
    ap.add_argument("--line", required=True, choices=sorted(LINES)); ap.add_argument("--replicates", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--max-updates", type=int, default=6000); ap.add_argument("--split", default=None, help="alternative SPLIT json (default data/SPLIT.json)")
    a = ap.parse_args(argv)
    data_dir = Path(a.data); labels = json.load(open(data_dir / "LABELS.json"))["units"]; split = json.load(open(a.split or (data_dir / "SPLIT.json")))
    opt_units, mon_units = split["benign_optimizer"], split["benign_monitor"]
    views = {u: FC.load_unit_views(data_dir / "views" / f"{u}.pt") for u in opt_units + mon_units}
    task_of = {u: int(labels[u]["task_id"]) for u in views}
    data = FitData(views, task_of, optimizer_units=opt_units, monitor_units=mon_units)
    fit_tasks, mon_tasks = sorted(task_of[u] for u in opt_units), sorted(task_of[u] for u in mon_units)
    spec = LINES[a.line]
    for r in a.replicates:
        fit_id = f"{a.line}|BG_TRANSFER|r{r}"
        job = FitJob(fit_id=fit_id, candidate_id=spec["candidate_id"], stage="BG_TRANSFER", replicate_id=r, numeric=NumericConfig(**spec["numeric"]),
                     seeds=seed_bundle("BG_TRANSFER", "BG_TRANSFER", a.line, r), fit_tasks=fit_tasks, monitor_tasks=mon_tasks, group=spec.get("group", "MH"),
                     budget_line=BG_TRANSFER_BUDGET_LINE, device=a.device, max_updates=a.max_updates, parent_experiment_id="MHGUARD_BG_TRANSFER_PI_MMLU_V1",
                     input_dataset_versions={"bg_pi_mmlu_views": str(data_dir), "split": split.get("seed"), "split_file": str(a.split or (data_dir / "SPLIT.json")), "n_optimizer": len(opt_units)}, ablation=spec.get("ablation"), baseline_family=spec.get("baseline_family"),
                     purpose="ENGINEERING", family_params=dict(spec.get("family_params", {})))
        out_dir = Path(a.out) / "fits" / f"{a.line}__r{r}"
        rec = fit_candidate(job, data, out_dir)
        fs = rec.get("fit_summary") or {}
        print(json.dumps({"fit": fit_id, "status": rec["status_and_attempts"]["status"], "updates": fs.get("updates"), "epochs": fs.get("epochs_run"), "stop": fs.get("stop_reason"),
                          "best_epoch": (rec.get("selected_checkpoint_and_model_artifact_uri") or {}).get("best_epoch"), "seconds": fs.get("seconds")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
