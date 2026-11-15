#!/usr/bin/env python
"""P8 search driver — the automatic stage loop after the user's approvals.

--phase clean  (after the INTERIM approval; runs while the attack collection continues; needs only clean data)
   prepare -> train P8_1_CORE (192) -> next --baselines -> train BASELINE clean-only families (48; native G deferred)
--phase full   (after the FULL approval)
   evaluate P8_1_CORE -> select -> report C-axis -> next
   -> train P8_2_NUMERIC (192) -> evaluate -> select -> next
   -> train P8_3_SEED (18) -> evaluate --combine-with P8_2_NUMERIC -> select (terminal) -> next
   -> train ABLATION (40) -> evaluate -> report ABLATION
   -> train BASELINE (native G 12, remaining rows) -> evaluate -> select -> next -> train BASELINE_SEED (10) -> evaluate --combine-with BASELINE -> select
   -> comparators -> corruption/attack alignment on the winner's replicate 0
Every step is idempotent (completed fits are skipped); the loop stops with a typed status when a selection returns
PENDING / NO_ELIGIBLE_CONFIG (nothing is forced), or when a step fails. `--from STEP` resumes. The package (P8.6,
D_calibration) is a separate user-gated command: run_p8_stage.py package.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _chain import PY, REPO, Chain, ChainStop  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1.orchestrate import fit_dir_name  # noqa: E402

CLEAN_STEPS = ["prepare", "train_P8_1_CORE", "next_baselines", "train_BASELINE_clean"]
FULL_STEPS = ["evaluate_P8_1_CORE", "select_P8_1_CORE", "report_P8_1_CORE", "next_P8_1_CORE", "train_P8_2_NUMERIC", "evaluate_P8_2_NUMERIC", "select_P8_2_NUMERIC", "next_P8_2_NUMERIC",
              "train_P8_3_SEED", "evaluate_P8_3_SEED", "select_P8_3_SEED", "next_P8_3_SEED", "train_ABLATION", "evaluate_ABLATION", "report_ABLATION",
              "train_BASELINE", "evaluate_BASELINE", "select_BASELINE", "next_BASELINE", "train_BASELINE_SEED", "evaluate_BASELINE_SEED", "select_BASELINE_SEED", "comparators", "alignment"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["clean", "full"], required=True); ap.add_argument("--root", required=True, help="Phase B root")
    ap.add_argument("--p8root", default=None, help="P8 root (default ROOT/p8)"); ap.add_argument("--from", dest="from_step", default=None)
    ap.add_argument("--approval", default=None, help="INTERIM approval (default ROOT/APPROVAL_INTERIM.json)"); ap.add_argument("--full-search", default=None, help="default ROOT/full/FULL.json")
    ap.add_argument("--features-dir", default="features", help="feature/binding directory under ROOT (a re-bind after a code change lives in a new directory)")
    ap.add_argument("--validation", default=None, help="INTERIM validation report (default ROOT/VALIDATION_INTERIM.json)")
    ap.add_argument("--split", default=str(REPO / "configs/phase2/task_split_successor_v4.json")); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=0, help="0 = the approval cap")
    ap.add_argument("--engineering-cap", type=int, default=0); ap.add_argument("--engineering-continue", type=int, default=0); ap.add_argument("--only-core", default=None)
    ap.add_argument("--support-override", default=None); ap.add_argument("--role-support-override", default=None); ap.add_argument("--engineering-folds", type=int, default=2); ap.add_argument("--engineering-tasks-per-fold", type=int, default=3)
    a = ap.parse_args(argv)
    root = Path(a.root); p8 = Path(a.p8root) if a.p8root else root / "p8"
    approval = Path(a.approval) if a.approval else root / "APPROVAL_INTERIM.json"
    full = Path(a.full_search) if a.full_search else root / "full" / "FULL.json"
    ch = Chain(root / f"SEARCH_{a.phase.upper()}_LOG.json", threads=a.threads)
    R = [PY, "scripts/p8/run_p8_stage.py"]
    eng_train = (["--engineering-cap", str(a.engineering_cap)] if a.engineering_cap else []) + (["--concurrency", str(a.concurrency)] if a.concurrency else [])
    eng_eval = (["--support-override", a.support_override] if a.support_override else []) + (["--role-support-override", a.role_support_override] if a.role_support_override else [])
    eng_next = ["--engineering-continue", str(a.engineering_continue)] if a.engineering_continue else []
    steps = CLEAN_STEPS if a.phase == "clean" else FULL_STEPS
    if a.from_step:
        if a.from_step not in steps:
            ap.error(f"--from must be one of {steps}")
        steps = steps[steps.index(a.from_step):]
    try:
        for step in steps:
            kind, _, stage = step.partition("_")
            if step == "prepare":
                ch.run(step, R + ["prepare", "--binding", root / a.features_dir / "InterimDfitCleanBinding.json", "--validation", (Path(a.validation) if a.validation else root / "VALIDATION_INTERIM.json"), "--approval", approval, "--split", a.split,
                                  "--out", p8, "--device", a.device, "--engineering-folds", a.engineering_folds, "--engineering-tasks-per-fold", a.engineering_tasks_per_fold], done_if=p8 / "P8_PREPARE.json")
            elif step == "next_baselines":
                ch.run(step, R + ["next", "--root", p8, "--baselines"], done_if=p8 / "BASELINE_schedule.json")
            elif step == "train_BASELINE_clean":
                ch.run(step, R + ["train", "--root", p8, "--stage", "BASELINE", "--threads", a.threads] + eng_train)      # no --full-search: native G rows are deferred, INTERIM scope governance
            elif kind == "train":
                cmd = R + ["train", "--root", p8, "--stage", stage, "--threads", a.threads] + eng_train
                if a.phase == "full":
                    cmd += ["--full-search", full]
                if stage == "P8_1_CORE" and a.only_core:
                    cmd += ["--only", a.only_core]
                r = ch.run(step, cmd)
                if r and r.get("summary", {}).get("TECHNICAL_BLOCKED"):
                    ch.steps.append({"step": step, "note": f"{r['summary']['TECHNICAL_BLOCKED']} fit(s) TECHNICAL_BLOCKED (durable cap reached); they stay recorded, the stage continues"})
            elif kind == "evaluate":
                cmd = R + ["evaluate", "--root", p8, "--stage", stage, "--full-search", full] + eng_eval
                if stage == "P8_3_SEED":
                    cmd += ["--combine-with", "P8_2_NUMERIC"]
                if stage == "BASELINE_SEED":
                    cmd += ["--combine-with", "BASELINE"]
                ch.run(step, cmd)
            elif kind == "select":
                r = ch.run(step, R + ["select", "--root", p8, "--stage", stage])
                out = (r or {}).get("outcome")
                if stage in ("P8_1_CORE", "P8_2_NUMERIC", "P8_3_SEED") and out in ("PENDING", "NO_ELIGIBLE_CONFIG") and not a.engineering_continue:
                    raise ChainStop(f"{stage} selection outcome {out}: the loop does not force a choice; inspect {p8 / 'stages' / stage / 'SELECTION.json'}")
            elif kind == "report":
                ch.run(step, R + ["report", "--root", p8, "--stage", stage])
            elif kind == "next":
                ch.run(step, R + ["next", "--root", p8, "--after", stage] + eng_next)
            elif step == "comparators":
                ch.run(step, R + ["comparators", "--root", p8, "--full-search", full] + (["--support-override", a.support_override] if a.support_override else []))
            elif step == "alignment":
                sel = json.loads((p8 / "stages" / "P8_3_SEED" / "SELECTION.json").read_text()); cfg = sel.get("selected_configuration")
                if cfg is None:
                    rows = json.loads((p8 / "stages" / "P8_3_SEED" / "SELECTOR_ROWS.json").read_text()); r0 = rows[0]
                    cfg = {"candidate_id": r0["candidate_id"], "numeric_portfolio_id": r0["numeric_portfolio_id"]}
                    ch.steps.append({"step": step, "note": "ENGINEERING: no selected configuration; alignment run on the first selector row"})
                fit_dir = None
                for r in json.loads((p8 / "P8_2_NUMERIC_schedule.json").read_text())["fits"]:
                    if r["candidate_id"] == cfg["candidate_id"] and str(r["numeric_portfolio_id"]) == str(cfg["numeric_portfolio_id"]) and int(r["replicate_id"]) == 0:
                        fit_dir = p8 / "stages" / "P8_2_NUMERIC" / "fits" / fit_dir_name(r["fit_id"])
                if fit_dir is None or not fit_dir.is_dir():
                    raise ChainStop("winner replicate 0 fit directory not found for the alignment analysis")
                rec = json.loads((fit_dir / "RUN_RECORD.json").read_text())
                alpha = rec["realized_config"]["numeric"]["alpha"]                 # the winner's own realised alpha (review F10), never another portfolio's
                ch.run(step, [PY, "scripts/p8/corruption_attack_alignment.py", "--full-search", full, "--fit-dir", fit_dir, "--alpha", alpha, "--device", a.device, "--out", p8 / "ALIGNMENT_WINNER_R0.json"])
        gate = ("Phase clean done: P8.1 and the clean-only comparator search are trained; the rest waits for the attack closure (run_phase_c_attack.py)." if a.phase == "clean"
                else f"Search done: comparator table {p8 / 'COMPARATORS.json'}, contrasts {p8}/CONTRASTS_C_AXIS_P8_1_CORE.json, ablation pairs {p8}/ABLATION_PAIRS.json. "
                     f"USER GATE for P8.6: run_p8_stage.py package --validate-only, then the P8_6_CALIBRATION approval, then package.")
        ch.finish("DONE", gate); return 0
    except ChainStop as exc:
        ch.finish("STOPPED", str(exc)); print(f"STOPPED: {exc}", file=sys.stderr); return 1


if __name__ == "__main__":
    sys.exit(main())
