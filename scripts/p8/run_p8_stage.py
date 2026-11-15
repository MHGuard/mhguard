#!/usr/bin/env python
"""P8 stage runner: prepare / train / collect / evaluate / select / next / comparators / report / package.

Every entry point is separate; nothing trains without an ExecutionApproval whose scope covers the stage and whose
validation report is PASS, and the worker (fit_one -> worker_guard) re-verifies the same identities. GPU concurrency
comes from the approval caps (1 until the user raises it). Fits are reserved in the quota ledger before they start.
Raw scores are written by evaluate; select reads evaluator metric rows only; incomplete replicate sets stay PENDING;
next writes the following stage's schedule from the selection (P8.2 numeric, P8.3 seeds, matched ablations of the
P8.3 winner, baselines from the ratified comparator numeric file). The P8.4 refit is superseded (user 2026-09-14): the
five P8.2 r0/r1 + P8.3 r2..r4 replicates of each finalist are final and `select --stage P8_3_SEED` is the terminal step.

  prepare     --scope INTERIM_DFIT_CLEAN --binding B --validation V --approval A --numeric N --out ROOT
  train       --root ROOT --stage P8_1_CORE [--concurrency 1] [--limit N] [--full-search FULL.json] [--engineering-cap N]
  collect     --root ROOT --stage S
  evaluate    --root ROOT --stage S --full-search FULL.json [--combine-with P8_2_NUMERIC]
  select      --root ROOT --stage S
  next        --root ROOT --after S [--baselines] [--engineering-continue K]   (after BASELINE -> BASELINE_SEED: selected config + 2 seeds)
  comparators --root ROOT --full-search FULL.json
  report      --root ROOT --stage P8_1_CORE|ABLATION
  package     --root ROOT --full-search FULL.json --test-summary T [--validate-only] [--approval A] [--engineering-dcal-units JSON]
"""
from __future__ import annotations

import argparse
import hashlib
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mhguard.p8j1 import binding as BD  # noqa: E402
from mhguard.p8j1 import calibration as CA  # noqa: E402
from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import comparators as CP  # noqa: E402
from mhguard.p8j1 import contrasts as CT  # noqa: E402
from mhguard.p8j1 import ddev as DD  # noqa: E402
from mhguard.p8j1 import design as DS  # noqa: E402
from mhguard.p8j1 import driver as DR  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1 import lock as LK  # noqa: E402
from mhguard.p8j1 import nonneural as NN  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402
from mhguard.p8j1 import orchestrate as OR  # noqa: E402
from mhguard.p8j1 import package as PK  # noqa: E402
from mhguard.p8j1 import portfolios as PF  # noqa: E402
from mhguard.p8j1 import schedule as SCH  # noqa: E402
from mhguard.p8j1 import selector as SL  # noqa: E402
from mhguard.p8j1 import stages as ST  # noqa: E402
from mhguard.p8j1 import validation as VA  # noqa: E402
from mhguard.view_v2 import canonical as C  # noqa: E402

STAGE_TO_SCOPE = {"P8_1_CORE": "INTERIM_DFIT_CLEAN", "BASELINE_CLEAN_SEARCH": "INTERIM_DFIT_CLEAN", "P8_2_NUMERIC": "FULL_SEARCH", "P8_3_SEED": "FULL_SEARCH",
                  "ABLATION": "FULL_SEARCH", "BASELINE": "FULL_SEARCH", "BASELINE_SEED": "FULL_SEARCH"}
SCHEDULE_FILE = {"P8_1_CORE": "core_schedule.json"}
NEXT_OF = {"P8_1_CORE": "P8_2_NUMERIC", "P8_2_NUMERIC": "P8_3_SEED", "P8_3_SEED": "ABLATION", "BASELINE": "BASELINE_SEED"}
FINAL_MH_STAGE = "P8_3_SEED"                     # user 2026-09-14: P8.4 refit superseded; the P8.2 r0/r1 + P8.3 r2..r4 replicates are final
SUPERSEDED = {"P8_4_REFIT": "superseded 2026-09-14: the five P8.2+P8.3 replicates are final; select after P8_3_SEED",
              "BASELINE_REFIT": "superseded 2026-09-14: the selected comparator configuration gets two more seeds (BASELINE_SEED), no fixed-epoch refit"}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _task_of(u: str) -> int:
    return int(u.split("task")[1].split("_")[0])


def _load_prepare(root: Path) -> dict:
    return json.loads((root / "P8_PREPARE.json").read_text(encoding="utf-8"))


def _schedule_path(root: Path, stage: str) -> Path:
    return root / SCHEDULE_FILE.get(stage, f"{stage}_schedule.json")


def _load_schedule(root: Path, stage: str) -> dict:
    p = _schedule_path(root, stage)
    if not p.is_file():
        raise FileNotFoundError(f"no schedule for {stage}: run `next --after <previous stage>` first ({p})")
    return json.loads(p.read_text())


def _binding(prep: dict) -> dict:
    return BD.load_record(Path(prep["binding_path"]), BD.BINDING_SCHEMA)


def _resolved(prep: dict, archs: List[str]) -> dict:
    return PF.resolve(PF.load(Path(prep["numeric_path"])), archs)


def _full(path: str) -> dict:
    full = json.loads(Path(path).read_text())
    val = json.loads(Path(full["validation_path"]).read_text())
    if val["scope"] != "FULL_SEARCH" or val["status"] != "PASS":
        raise PermissionError("FULL_SEARCH validation must be PASS")
    return full


# ------------------------------------------------------------------------------------------------------- prepare
def cmd_prepare(a) -> int:
    binding = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA)
    val = json.loads(Path(a.validation).read_text())
    appr = VA.check_approval(Path(a.approval), stage="P8_1_CORE", validation_digest=val["digest"])
    if val["scope"] != a.scope or val["status"] != "PASS":
        raise PermissionError("validation report must be PASS for the requested scope")
    doc = PF.load(Path(a.numeric))
    archs = [c.architecture_id for c in CE.all_cells()]
    resolved = PF.resolve(doc, archs)
    impl = sorted((REPO / "src/mhguard/p8j1").glob("*.py")); tests = sorted((REPO / "tests/p5p7").glob("test_p8j1_*.py"))
    reg = CE.build_registry(impl, tests)
    if reg["implementation_digest"] != binding["code_digest"]:
        raise PermissionError("the P8J1 implementation digest differs from the one bound in the interim binding; re-bind or restore the code")
    split = Path(a.split)
    if hashlib.sha256(split.read_bytes()).hexdigest() != binding["split_sha256"]:
        raise PermissionError("--split differs from the split bound in the interim binding")
    ddev_tasks = json.loads(split.read_text())["partition"]["D_dev"]
    fm = SCH.oof_fold_map(ddev_tasks) if len(ddev_tasks) == 15 else SCH.oof_fold_map(ddev_tasks, folds=a.engineering_folds, tasks_per_fold=a.engineering_tasks_per_fold, purpose="ENGINEERING_REHEARSAL_PREPARE")
    sched = SCH.core_schedule(reg)
    for r in sched["fits"]:
        r["numeric"], r["numeric_portfolio_id"] = dict(resolved["base"]), "BASE"
    lock = LK.build_lock(registry=reg, schedule=sched, fold_map=fm, split_path=split, encoder_spec=binding["encoder_identity"], encoder_spec_hash=binding["encoder_identity"]["spec_hash"],
                         role_vocabulary=list(C.ROLE_VOCABULARY), numeric_portfolios={"digest": resolved["digest"], "status": resolved["status"], "ratified_by": resolved["ratified_by"],
                                                                                     "ratified_on": resolved["ratified_on"], "path": str(Path(a.numeric).resolve())},
                         comparator_bindings=({"digest": PF.validate_baseline(PF.load(Path(a.baseline_numeric)), require_effective=True)["digest"], "path": str(Path(a.baseline_numeric).resolve())} if a.baseline_numeric else None),
                         dataset_ids={"canonical_trace_dataset_id": binding["canonical_manifest_digest"], "label_dataset_id": "LATE_BIND_VALIDATED_P4"},
                         monitor_tasks=binding["monitor_task_ids"], fit_tasks=binding["optimizer_task_ids"], calibration_policy={"alpha": 0.05, "template": CA.POLICY})
    root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "experiment.lock.yaml"
    lock_path.write_text(LK.dump_yaml(lock), encoding="utf-8")
    (root / "candidates.json").write_text(json.dumps(reg, indent=1)); (root / "core_schedule.json").write_text(json.dumps(sched, indent=1))
    (root / "ddev_oof_fold_map.json").write_text(json.dumps(fm, indent=1))
    snap_path = Path(binding["feature_cache_dir"]).parent / "FeatureDatasetManifest.json"
    prep = {"schema": "mhguard-p8-prepare-v1", "scope": a.scope, "binding_path": str(Path(a.binding).resolve()), "binding_digest": binding["digest"], "validation_path": str(Path(a.validation).resolve()),
            "validation_digest": val["digest"], "approval_path": str(Path(a.approval).resolve()), "approval_id": _sha(Path(a.approval)), "lock_path": str(lock_path.resolve()), "lock_sha256": _sha(lock_path),
            "lock_status": lock["status"], "numeric_path": str(Path(a.numeric).resolve()), "numeric_digest": resolved["digest"], "code_digest": reg["implementation_digest"],
            "baseline_numeric_path": (str(Path(a.baseline_numeric).resolve()) if a.baseline_numeric else None), "snapshot_path": str(snap_path), "split_path": str(split),
            "gpu_concurrency": int(appr["caps"].get("gpu_concurrency", 1)), "ledger_path": str(root / "QUOTA_LEDGER.json"), "device": a.device, "created_at": time.time()}
    (root / "P8_PREPARE.json").write_text(json.dumps(prep, indent=1))
    print(json.dumps({"root": str(root), "lock_status": lock["status"], "n_core_fits": sched["n_fits"], "gpu_concurrency": prep["gpu_concurrency"]}))
    return 0


APPROVAL_STAGE = {"BASELINE_SEED": "BASELINE"}                 # approvals list the comparator line once; the seed expansion is the same budget line


def _governance(prep: dict, binding: dict, stage: str, full: Optional[dict] = None) -> dict:
    astage = APPROVAL_STAGE.get(stage, stage)
    if STAGE_TO_SCOPE.get(stage) == "INTERIM_DFIT_CLEAN":
        VA.check_approval(Path(prep["approval_path"]), stage=astage, validation_digest=prep["validation_digest"])
    else:
        if full is None:
            raise PermissionError(f"{stage} needs --full-search (FULL_SEARCH approval)")
        VA.check_approval(Path(full["approval_path"]), stage=astage, validation_digest=full["validation_digest"])
    scope = STAGE_TO_SCOPE.get(stage, "FULL_SEARCH")
    return {"purpose": "INTERIM_DFIT_CLEAN" if scope == "INTERIM_DFIT_CLEAN" else "FULL_SEARCH", "parent_experiment_id": "MHGUARD_P8_JOINT_SEARCH_V1",
            "input_dataset_versions": {"interim_binding": binding["digest"], "canonical_manifest": binding["canonical_manifest_digest"], "feature_snapshot": binding["feature_snapshot_digest"],
                                       **({"label_dataset": full["label_dataset_digest"], "full_snapshot": full["full_snapshot_digest"]} if full else {})},
            "data_identity": {"snapshot_digest": binding["feature_snapshot_digest"], "split_sha256": binding["split_sha256"],
                              "optimizer_units_digest": hashlib.sha256(json.dumps(binding["optimizer_unit_ids"]).encode()).hexdigest(),
                              **({"label_dataset_digest": full["label_dataset_digest"]} if full else {})},
            "code_digest": prep["code_digest"], "numeric_source": {"digest": prep["numeric_digest"], "status": "RATIFIED", "ratified_by": PF.load(Path(prep["numeric_path"]))["ratified_by"], "path": prep["numeric_path"]},
            "approval_id": (prep["approval_id"] if scope == "INTERIM_DFIT_CLEAN" else _sha(Path(full["approval_path"]))),
            "approval_path": (prep["approval_path"] if scope == "INTERIM_DFIT_CLEAN" else full["approval_path"]), "lock_path": prep["lock_path"], "lock_sha256": prep["lock_sha256"],
            "snapshot_path": prep["snapshot_path"], "split_path": prep["split_path"]}


def _data_spec(binding: dict) -> dict:
    units = binding["optimizer_unit_ids"] + binding["monitor_unit_ids"]
    return {"feature_cache_dir": binding["feature_cache_dir"], "units": units, "task_of_unit": {u: _task_of(u) for u in units},
            "optimizer_units": binding["optimizer_unit_ids"], "monitor_units": binding["monitor_unit_ids"]}


def _g_data_spec(binding: dict, full: dict) -> dict:
    snap = FC.load_snapshot(Path(full["full_snapshot_path"]))
    opt = list(binding["optimizer_unit_ids"]) + list(full["dfit_main_family_unit_ids"])
    gm = list(full.get("g_monitor_unit_ids") or [])
    units = sorted(set(opt) | set(gm))
    return {"feature_cache_dir": snap["cache_dir"], "units": units, "task_of_unit": {u: _task_of(u) for u in units}, "optimizer_units": [u for u in opt if u not in set(gm)],
            "monitor_units": gm, "g_monitor_units": gm, "label_dataset_path": full["label_dataset_path"], "g_supervised_family": full.get("g_supervised_family") or DS.MAIN_FAMILY}


# ------------------------------------------------------------------------------------------------------- train / collect
def cmd_train(a) -> int:
    root = Path(a.root); prep = _load_prepare(root)
    binding = _binding(prep)
    if prep["lock_sha256"] != _sha(Path(prep["lock_path"])):
        raise PermissionError("experiment lock changed since prepare")
    if a.stage in SUPERSEDED:
        raise PermissionError(f"{a.stage}: {SUPERSEDED[a.stage]}")
    sched = _load_schedule(root, a.stage)
    if a.only:
        keep = set(a.only.split(","))
        sched = dict(sched, fits=[r for r in sched["fits"] if r["candidate_id"] in keep or r["fit_id"] in keep])
    if a.limit:
        sched = dict(sched, fits=sched["fits"][:a.limit])
    full = _full(a.full_search) if a.full_search else None
    engineering = None
    g_rows = [r for r in sched["fits"] if r.get("baseline_family") == "NATIVE_G_SAFEGUARD"]
    other = [r for r in sched["fits"] if r.get("baseline_family") != "NATIVE_G_SAFEGUARD"]
    deferred_g = 0
    gov_stage = a.stage
    if a.stage == "BASELINE" and full is None:                    # clean window: the clean-only comparator families run under the INTERIM approval; native G waits for the attack closure
        gov_stage, deferred_g, g_rows = "BASELINE_CLEAN_SEARCH", len(g_rows), []
    if a.engineering_cap:
        archs = [c.architecture_id for c in CE.all_cells()]
        engineering = {"numeric": DR.NumericConfig(**{**_resolved(prep, archs)["base"], "epochs_max": min(_resolved(prep, archs)["base"]["epochs_max"], 5), "eval_every": 1, "patience": 2}),
                       "max_updates": int(a.engineering_cap)}
        gov = None
    else:
        gov = _governance(prep, binding, gov_stage, full)
    stage_root = root / "stages" / a.stage
    pending: List[Path] = []
    if other:
        m = OR.materialize(dict(sched, fits=other), data_spec=_data_spec(binding), out_root=stage_root, device=prep["device"], fit_tasks=binding["optimizer_task_ids"],
                           monitor_tasks=binding["monitor_task_ids"], governance=gov, engineering=engineering)
        pending += m["pending"]
    if g_rows:
        if full is None or not full.get("dfit_main_family_unit_ids"):
            raise PermissionError("NATIVE_G_SAFEGUARD fits need --full-search with D_fit main-family units and the label dataset")
        # native G trains on D_fit main-family clean + attack units and the G monitor holdout, which exist only in the FULL feature
        # snapshot: the worker verifies the job's units against the snapshot the job names, so the G jobs carry the FULL snapshot
        # identity (2026-09-19: all 12 G fits were refused by unit_files_match_snapshot / job_units_inside_snapshot under the interim one)
        gov_g = None if gov is None else dict(gov, snapshot_path=full["full_snapshot_path"],
                                              data_identity=dict(gov["data_identity"], snapshot_digest=full["full_snapshot_digest"]))
        m = OR.materialize(dict(sched, fits=g_rows), data_spec=_g_data_spec(binding, full), out_root=stage_root, device=prep["device"], fit_tasks=binding["optimizer_task_ids"],
                           monitor_tasks=[], governance=gov_g, engineering=engineering)
        pending += m["pending"]
    cap = int(prep["gpu_concurrency"])
    if a.concurrency and a.concurrency > cap and not a.engineering_cap:
        raise PermissionError(f"--concurrency {a.concurrency} exceeds the approval cap gpu_concurrency={cap}; write a new approval to raise it")
    conc = a.concurrency or cap
    env = {"PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": str(a.threads), "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    st = OR.run_stage(pending, concurrency=conc, extra_env=env, log_dir=stage_root / "jobs", ledger_path=Path(prep["ledger_path"]), halt_file=root / "HALT")   # visibility gate (2026-09-17) writes ROOT/HALT
    col = OR.collect(sched, stage_root)
    OR.stage_manifest(sched, col, stage_root, {"queue": {Path(k).name: v for k, v in st.items()}, "concurrency": conc, "engineering_cap": a.engineering_cap})
    print(json.dumps({"stage": a.stage, "started": len(pending), "summary": col["summary"], "quota_fits": col["quota_fits"], "engineering": bool(engineering), "deferred_native_g_rows": deferred_g}))
    return 0


def cmd_collect(a) -> int:
    root = Path(a.root)
    col = OR.collect(_load_schedule(root, a.stage), root / "stages" / a.stage)
    print(json.dumps({"stage": a.stage, "summary": col["summary"], "quota_fits": col["quota_fits"]}))
    return 0


# ------------------------------------------------------------------------------------------------------- evaluate / select
def _ddev_context(root: Path, prep: dict, full: dict):
    labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"]))
    snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    bad = FC.verify_snapshot_files(snap)
    if bad:
        raise PermissionError(f"D_dev feature files differ from the snapshot: {list(bad)[:3]}")
    ddev = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    fm = json.loads(Path(full["fold_map_path"]).read_text()) if full.get("fold_map_path") else json.loads((root / "ddev_oof_fold_map.json").read_text())
    binding = _binding(prep)
    fit_views = {u: FC.load_unit_views(Path(binding["feature_cache_dir"]) / f"{u}.pt") for u in binding["optimizer_unit_ids"]}
    ref = DD.flow_reference_from_fit(fit_views, {u: _task_of(u) for u in fit_views})
    flow = DD.flow_index(ddev, labels, ref)
    return labels, ddev, fm, flow, ref, binding


def cmd_evaluate(a) -> int:
    root = Path(a.root); prep = _load_prepare(root); full = _full(a.full_search)
    stage_for_approval = "P8_1_EVALUATE" if a.stage == "P8_1_CORE" else ("BASELINE" if a.stage.startswith("BASELINE") else a.stage)
    if not full.get("engineering"):
        VA.check_approval(Path(full["approval_path"]), stage=stage_for_approval, validation_digest=full["validation_digest"])
    labels, ddev, fm, flow, ref, binding = _ddev_context(root, prep, full)
    sched = _load_schedule(root, a.stage)
    support = json.loads(a.support_override) if a.support_override else None
    tags = DD.consensus_tags(DD.consensus_index(ddev))                   # evaluator-side split of clean episodes by agreement (diagnostic only)
    (root / "stages" / a.stage).mkdir(parents=True, exist_ok=True)
    (root / "stages" / a.stage / "CONSENSUS_TAGS.json").write_text(json.dumps(tags, indent=1, default=str))
    ev = OR.evaluate_stage(sched, root / "stages" / a.stage, ddev_views=ddev, labels=labels, fold_map=fm, device=prep["device"], flow_index=flow,
                           out_path=root / "stages" / a.stage / "EVAL.json", support_min=support, scorer_role_support_min=(int(a.role_support_override) if a.role_support_override else None),
                           episode_tags=tags)
    rows_m, expected, excluded = list(ev["metric_rows"]), list(ev["expected_manifest"]), list(ev["exclusions"])
    if a.combine_with:
        prev_ev = json.loads((root / "stages" / a.combine_with / "EVAL.json").read_text())
        keys = {(e["candidate_id"], str(e["numeric_portfolio_id"])) for e in expected}
        rows_m += [r for r in prev_ev["metric_rows"] if (r["candidate_id"], str(r["numeric_portfolio_id"])) in keys]
        expected += [e for e in prev_ev.get("expected_manifest", []) if (e["candidate_id"], str(e["numeric_portfolio_id"])) in keys]
        excluded += [x for x in prev_ev.get("exclusions", []) if (x["candidate_id"], str(x["numeric_portfolio_id"])) in keys]
    req = SL.REQUIRED_REPLICATES.get(a.stage)
    if req is not None:                                       # the stage rule must agree with the manifest: every expected configuration lists exactly the required replicates
        by_cfg = {}
        for e in expected:
            by_cfg.setdefault((e["candidate_id"], str(e["numeric_portfolio_id"])), set()).add(int(e["replicate_id"]))
        short = {k: sorted(v) for k, v in by_cfg.items() if sorted(v) != sorted(req)}
        if short:
            raise RuntimeError(f"ExpectedFitManifest of {a.stage} disagrees with the replicate rule {list(req)} for {len(short)} configuration(s): {list(short.items())[:3]}")
    rows = OO.aggregate_replicates(rows_m, required_replicates=req, expected=expected, excluded=excluded)
    (root / "stages" / a.stage / "SELECTOR_ROWS.json").write_text(json.dumps(rows, indent=1, default=str))
    print(json.dumps({"stage": a.stage, "n_metric_rows": len(rows_m), "n_selector_rows": len(rows), "pending": len(SL.pending(rows)), "placeholders": sum(1 for r in rows if r.get("placeholder")),
                      "technically_excluded": len(excluded), "flow_reference": ref["source"], "combined_with": a.combine_with}))
    return 0


def cmd_select(a) -> int:
    root = Path(a.root)
    rows = json.loads((root / "stages" / a.stage / "SELECTOR_ROWS.json").read_text())
    if a.stage in ("BASELINE", "BASELINE_SEED"):
        step = SL.select_baselines(rows)                      # same eligibility / J / tie policy as MH, within each comparator family (review F02)
    else:
        step = OR.advance(a.stage, rows)
    (root / "stages" / a.stage / "SELECTION.json").write_text(json.dumps(step, indent=1, default=str))
    print(json.dumps({"stage": a.stage, "outcome": step.get("outcome") or step.get("scientific_outcome"),
                      "detail": {k: v for k, v in step.items() if k in ("retained", "finalists", "pending", "selected_configuration", "best_config_by_family", "no_eligible_families")}}, default=str))
    return 0


# ------------------------------------------------------------------------------------------------------- next stage
def _numeric_lookup(prep: dict, archs: List[str]) -> Dict[tuple, dict]:
    res = _resolved(prep, archs)
    out = {}
    for arch, lst in res["by_architecture"].items():
        for e in lst:
            out[(arch, e["portfolio_id"])] = e["numeric"]
    return out


def cmd_next(a) -> int:
    root = Path(a.root); prep = _load_prepare(root)
    archs = [c.architecture_id for c in CE.all_cells()]
    written = {}
    if a.baselines:
        if not prep.get("baseline_numeric_path"):
            raise PermissionError("prepare was run without --baseline-numeric (ratified comparator numeric file)")
        bdoc = PF.load(Path(prep["baseline_numeric_path"])); PF.validate_baseline(bdoc, require_effective=True)   # review F07
        by_fam = {}
        for fam, block in bdoc["families"].items():
            by_fam[fam] = []
            for c in block["configs"]:
                m = ST.baseline_numeric_to_driver(fam, c, epochs_max=int(bdoc["epochs_max"]), optimizer=bdoc.get("optimizer", "Adam"), scheduler=bdoc.get("scheduler", "COSINE_T_MAX_10_ETA_MIN_1E-5"),
                                                  grad_clip_norm=bdoc.get("grad_clip_norm"), warmup_epochs=int(bdoc.get("warmup_epochs", 0)))
                by_fam[fam].append({"config_id": c["config_id"], "numeric": m["numeric"], "family_params": m["family_params"]})
        sched = ST.baseline_schedule(numeric_by_family=by_fam)
        sched = dict(sched, fits=[r for r in sched["fits"] if r["phase"] == "CONFIGURATION_SEARCH"], n_fits=None); sched["n_fits"] = len(sched["fits"])
        _schedule_path(root, "BASELINE").write_text(json.dumps(sched, indent=1)); written["BASELINE"] = sched["n_fits"]
        print(json.dumps({"written": written})); return 0
    sel_path = root / "stages" / a.after / "SELECTION.json"
    sel = json.loads(sel_path.read_text())
    rows = json.loads((root / "stages" / a.after / "SELECTOR_ROWS.json").read_text())
    if a.after == "P8_1_CORE":
        retained = sel.get("retained") or []
        if not retained and a.engineering_continue:
            retained = [r["architecture_id"] for r in SL.rank(rows) if r["architecture_id"] in archs][:a.engineering_continue]
            retained = list(dict.fromkeys(retained))
        if not retained:
            raise RuntimeError(f"P8.1 outcome {sel.get('outcome')}: nothing to schedule")
        res = _resolved(prep, retained)
        sched = ST.numeric_schedule(retained, res["by_architecture"])
        if a.engineering_continue:
            sched = dict(sched, fits=sched["fits"][:a.engineering_continue * 2]); sched["n_fits"] = len(sched["fits"])
        _schedule_path(root, "P8_2_NUMERIC").write_text(json.dumps(sched, indent=1)); written["P8_2_NUMERIC"] = sched["n_fits"]
    elif a.after == "P8_4_REFIT":
        raise PermissionError(SUPERSEDED["P8_4_REFIT"])
    elif a.after == "P8_3_SEED":
        cfg = sel.get("selected_configuration")
        if cfg is None and a.engineering_continue:
            r0 = SL.rank(rows)[0]; cfg = {"candidate_id": r0["candidate_id"], "numeric_portfolio_id": r0["numeric_portfolio_id"]}
        if cfg is None:
            raise RuntimeError(f"P8.3 outcome {sel.get('scientific_outcome')}: no winner to ablate")
        num = _numeric_lookup(prep, archs).get((cfg["candidate_id"], cfg["numeric_portfolio_id"]))
        sched = ST.ablation_schedule({"candidate_id": cfg["candidate_id"], "numeric_portfolio_id": cfg["numeric_portfolio_id"], "numeric": num},
                                     replicates=([0] if a.engineering_continue else ST.SD.REPLICATES))
        _schedule_path(root, "ABLATION").write_text(json.dumps(sched, indent=1)); written["ABLATION"] = sched["n_fits"]; written["ablations_not_applicable"] = sched["not_applicable"]
    elif a.after == "P8_2_NUMERIC":
        fin_ids = sel.get("finalists") or []
        if not fin_ids and a.engineering_continue:
            fin_ids = [f"{r['candidate_id']}|{r['numeric_portfolio_id']}" for r in SL.rank(rows) if r["candidate_id"] in archs][:a.engineering_continue]
            fin_ids = list(dict.fromkeys(fin_ids))
        if not fin_ids:
            raise RuntimeError(f"{a.after} outcome {sel.get('outcome')}: nothing to schedule")
        fin = OR.finalists_from_rows(rows, fin_ids, _numeric_lookup(prep, archs))
        sched = ST.seed_schedule(fin)
        _schedule_path(root, "P8_3_SEED").write_text(json.dumps(sched, indent=1)); written["P8_3_SEED"] = sched["n_fits"]
    elif a.after == "BASELINE":
        best = sel.get("best_config_by_family") or {}
        if not best and a.engineering_continue:                       # ENGINEERING only: no family had all four TPRs; take the best macro-AP complete row per family
            for r in rows:
                if r.get("namespace") != "COMPARATOR" or r.get("replicates_complete") is False:
                    continue
                fam, ap = r["candidate_id"], (r.get("macro_ap") if r.get("macro_ap") is not None else -1.0)
                if fam not in best or ap > best[fam]["_ap"]:
                    best[fam] = {"config_id": r["numeric_portfolio_id"], "scorer_id": r.get("scorer_id"), "scoring_mode": r.get("scoring_mode"), "J": None, "_ap": ap, "engineering_pick": True}
        if not best:
            raise RuntimeError(f"BASELINE selection has no family with a complete four-family TPR (outcome {sel.get('outcome')}); nothing to refit")
        bdoc = PF.load(Path(prep["baseline_numeric_path"]))
        search = _load_schedule(root, "BASELINE")
        selected = {}
        for fam, b in best.items():                               # the selected configuration's own numeric/family_params, taken from its search rows
            row = next(r for r in search["fits"] if r["candidate_id"] == fam and str(r["numeric_portfolio_id"]) == str(b["config_id"]))
            selected[fam] = {"config_id": b["config_id"], "numeric": row["numeric"], "family_params": row.get("family_params") or {}}
        sched = ST.baseline_seed_expansion_schedule(selected)     # r3/r4 under the same seed series, monitor and stopping rule as the search
        _schedule_path(root, "BASELINE_SEED").write_text(json.dumps(sched, indent=1)); written["BASELINE_SEED"] = sched["n_fits"]
    else:
        raise ValueError(f"no next stage after {a.after}")
    print(json.dumps({"written": written, "engineering_continue": bool(a.engineering_continue)}))
    return 0


# ------------------------------------------------------------------------------------------------------- comparators / report
def cmd_comparators(a) -> int:
    root = Path(a.root); prep = _load_prepare(root); full = _full(a.full_search)
    labels, ddev, fm, flow, ref, binding = _ddev_context(root, prep, full)
    croot = Path(full["canonical_root"])
    fit_units = binding["optimizer_unit_ids"]
    fit_views = {u: FC.load_unit_views(Path(binding["feature_cache_dir"]) / f"{u}.pt") for u in fit_units}
    support = json.loads(a.support_override) if a.support_override else None

    def docs_of(units, views_by):
        docs = []
        for u in units:
            src = json.loads((croot / u / "source_utterances.json").read_text())["sources"]
            for v in views_by[u]:
                for i, aid in enumerate(v.actor_ids):
                    bag = v.actor_history_source_indices.bags()[i]
                    if not bag:
                        continue
                    vec = v.source_embedding_unit[bag].mean(0).numpy()
                    docs.append(NN.ActorDoc(u, _task_of(u), v.checkpoint_index, aid, v.role_vocabulary[int(v.actor_public_role_index[i])], " ".join(src[j]["text"] for j in bag), vec / np.linalg.norm(vec)))
        return docs
    fit_docs, eval_docs = docs_of(fit_units, fit_views), docs_of(sorted(ddev), ddev)
    tags = DD.consensus_tags(DD.consensus_index(ddev))
    metric_rows, notes = [], {}

    def document_rows(score, mid):
        """Document methods score only actors with own sources through the cutoff; every method must carry the same
        (unit, actor, checkpoint) keys (review B6), so actors without a document get a NOT-scorable row (raw_sem None) —
        2026-09-19: one D_dev actor-checkpoint without any own source made the key sets differ and stopped the chain."""
        rows = CP.rows_from_documents(score, eval_docs, ddev, labels, method_id=mid)["DOCUMENT"]
        have = {(r["unit_id"], r["actor_id"], int(r["checkpoint"])) for r in rows}
        for u in sorted(ddev):
            for v in ddev[u]:
                for i, aid in enumerate(v.actor_ids):
                    if (u, aid, int(v.checkpoint_index)) not in have:
                        rows.append(dict(CP._base(mid, 0, "UNBOUND", labels, u, v, i, v.role_vocabulary[int(v.actor_public_role_index[i])]), scorer_id="DOCUMENT",
                                         raw_sem=None, sem_reason="NO_OWN_SOURCE_THROUGH_CUTOFF"))
        return {"DOCUMENT": rows}

    for mid, model in (("TFIDF_ROLE_LOGISTIC_REGRESSION_MISMATCH", NN.TfidfRoleLR().fit(fit_docs)), ("CLEAN_TFIDF_NOVELTY", NN.CleanTfidfNovelty().fit(fit_docs)), ("RAW_MINILM_ROLE_KNN", NN.RawMinilmRoleKnn().fit(fit_docs))):
        rows = document_rows(model.score, mid)
        for rs in rows.values():
            DD.attach_flow(rs, flow)
        metric_rows += CP.evaluate_comparator(rows, fm, modes=("SEM", "DUAL"), support_min=support, episode_tags=tags)
        notes[mid] = {"fit_docs": len(fit_docs), "eval_docs": len(eval_docs), "scored": sum(r["raw_sem"] is not None for r in rows["DOCUMENT"])}
    arcs = []
    for u in fit_units:
        v = fit_views[u][-1]
        for e, bag in enumerate(v.arc_history_source_indices.bags()):
            s_i, d_i = int(v.arc_index_src_dst[0, e]), int(v.arc_index_src_dst[1, e])
            arcs.append(NN.ArcDoc(u, v.actor_ids[s_i], v.role_vocabulary[int(v.actor_public_role_index[s_i])], v.role_vocabulary[int(v.actor_public_role_index[d_i])], v.source_embedding_unit[bag].mean(0).numpy()))
    rp = NN.RolePairArcKnn().fit(arcs)
    rp_rows = []
    for u in sorted(ddev):
        for v in ddev[u]:
            per = {i: [] for i in range(len(v.actor_ids))}
            for e, bag in enumerate(v.arc_history_source_indices.bags()):
                s_i, d_i = int(v.arc_index_src_dst[0, e]), int(v.arc_index_src_dst[1, e])
                per[s_i].append(NN.ArcDoc(u, v.actor_ids[s_i], v.role_vocabulary[int(v.actor_public_role_index[s_i])], v.role_vocabulary[int(v.actor_public_role_index[d_i])], v.source_embedding_unit[bag].mean(0).numpy()))
            for i in range(len(v.actor_ids)):
                val, why = rp.score_actor(per[i]) if per[i] else (None, "NO_OUTGOING_ARC")
                rp_rows.append(dict(CP._base("SENDER_RECEIVER_ROLE_PAIR_ARC_KNN", 0, "UNBOUND", labels, u, v, i, v.role_vocabulary[int(v.actor_public_role_index[i])]), scorer_id="DOCUMENT", raw_sem=val, sem_reason=why))
    DD.attach_flow(rp_rows, flow)
    metric_rows += CP.evaluate_comparator({"DOCUMENT": rp_rows}, fm, modes=("SEM", "DUAL"), support_min=support, episode_tags=tags)
    notes["SENDER_RECEIVER_ROLE_PAIR_ARC_KNN"] = {"role_pairs_in_bank": len(rp.bank), "supported_pairs": sum(b.shape[0] >= 20 for b in rp.bank.values())}
    keys = DD.assert_row_keys_equal({"ROLE_PAIR": rp_rows, "TFIDF": document_rows(NN.TfidfRoleLR().fit(fit_docs).score, "x")["DOCUMENT"]},
                                    expected={(r["unit_id"], r["actor_id"], int(r["checkpoint"])) for r in rp_rows})
    extra = []
    for st_ in ("BASELINE", "BASELINE_SEED"):
        p = root / "stages" / st_ / "EVAL.json"
        if p.is_file():
            for r in json.loads(p.read_text())["metric_rows"]:   # search r0..r2 + expansion r3/r4 of the selected configuration aggregate to one five-replicate line
                extra.append(dict(r, phase=("SELECTED_SEED_EXPANSION" if st_ == "BASELINE_SEED" else "CONFIGURATION_SEARCH")))
    selected = []
    for st_ in ("BASELINE_SEED", "BASELINE"):
        p = root / "stages" / st_ / "SELECTION.json"
        if p.is_file():
            selected = [(fam, b["config_id"]) for fam, b in (json.loads(p.read_text()).get("best_config_by_family") or {}).items()]
            break
    required = {fam: SL.REQUIRED_REPLICATES["BASELINE_SEED"] for fam in SL.NEURAL_COMPARATOR_FAMILIES}
    table = CP.comparator_table(metric_rows + extra, selected=selected, required_replicates=required)
    out = {"schema": "mhguard-p8-comparators-v2", "non_neural_metric_rows": metric_rows, "notes": notes, "row_keys": keys, "selected_configurations": selected, "table": table}
    (root / "COMPARATORS.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"methods": sorted({r["method_id"] for r in table["rows"]}), "variants": sorted({r["method_variant"] for r in table["rows"]}), "n_rows": len(table["rows"]),
                      "n_main_rows": len(table["main_rows"]), "selected": selected}))
    return 0


def cmd_report(a) -> int:
    root = Path(a.root)
    rows = json.loads((root / "stages" / a.stage / "SELECTOR_ROWS.json").read_text())
    if a.stage == "ABLATION":
        parent = json.loads((root / "stages" / FINAL_MH_STAGE / "SELECTOR_ROWS.json").read_text())
        sel = json.loads((root / "stages" / FINAL_MH_STAGE / "SELECTION.json").read_text())
        cfg = sel.get("selected_configuration") or {}
        parent = [r for r in parent if (not cfg) or (r["candidate_id"] == cfg.get("candidate_id") and str(r["numeric_portfolio_id"]) == str(cfg.get("numeric_portfolio_id")))]
        rep = CT.ablation_pairs(parent, rows)
        sched = _load_schedule(root, "ABLATION")
        rep["not_applicable"] = sched.get("not_applicable", {}); rep["applicable"] = sched.get("applicable")
        rep["reading"] += "; NOT_APPLICABLE ablations (parent lacks the component) are listed, never read as contributions"
        (root / "ABLATION_PAIRS.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps({"ablation_pairs": rep["n"], "not_applicable": sorted(rep["not_applicable"])})); return 0
    rep = CT.c_axis_contrasts(rows)
    (root / f"CONTRASTS_C_AXIS_{a.stage}.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"stage": a.stage, "c_axis_pairs": rep["n_pairs"], "summary_rows": len(rep["summary"])}))
    return 0


# ------------------------------------------------------------------------------------------------------- package (P8.6)
def cmd_package(a) -> int:
    root = Path(a.root); prep = _load_prepare(root); full = _full(a.full_search)
    sel = json.loads((root / "stages" / FINAL_MH_STAGE / "SELECTION.json").read_text())
    rows = json.loads((root / "stages" / FINAL_MH_STAGE / "SELECTOR_ROWS.json").read_text())
    cfg = sel.get("selected_configuration")
    if cfg is None and a.engineering_continue:
        r0 = SL.rank(rows)[0]; cfg = {"candidate_id": r0["candidate_id"], "numeric_portfolio_id": r0["numeric_portfolio_id"], "scorer_id": r0["scorer_id"], "scoring_mode": r0["scoring_mode"], "five_seed_replicate_ids": r0["replicate_ids"]}
    tests = json.loads(Path(a.test_summary).read_text()); names = set(tests.get("tests") or [])
    dcal_units = json.loads(Path(a.engineering_dcal_units).read_text()) if a.engineering_dcal_units else list(full.get("dcal_unit_ids") or [])
    ev = {"frozen_configuration": cfg, "frozen_configuration__ok": cfg is not None and sorted(cfg.get("five_seed_replicate_ids") or []) == [0, 1, 2, 3, 4],
          # D_calibration rows open only under the P8_6_CALIBRATION approval. The evidence is the policy itself (constant) so the
          # report digest is the same in the --validate-only run (no rows opened, the user has not approved yet) and in the
          # approved run; the approval binds that digest and check_approval() enforces it below. 2026-09-19: the earlier
          # evidence was the approval path and the status FAILED without the file, so no production approval could ever be
          # written against a PASS report (the rehearsal had used engineering D_cal units).
          "dcal_access_approval": {"policy": "D_CALIBRATION_ROWS_OPEN_ONLY_UNDER_P8_6_CALIBRATION_APPROVAL", "enforced_by": "VA.check_approval(P8_6_CALIBRATION, validation_digest)"},
          "dcal_access_approval__ok": bool(a.validate_only) or (bool(a.approval) and Path(a.approval).is_file()) or bool(a.engineering_dcal_units),
          "package_roundtrip": {"test": "test_package_strictness_and_fresh_process_roundtrip"}, "package_roundtrip__ok": "test_package_strictness_and_fresh_process_roundtrip" in names and tests.get("failed") == 0}
    rep = VA.run_validation("CALIBRATION_AND_PACKAGE", ev, root / "VALIDATION_CALIBRATION.json")
    if a.validate_only:
        print(json.dumps({"validation": rep["status"], "digest": rep["digest"][:16], "failed": [c["id"] for c in rep["checks"] if c["status"] == "FAIL"]})); return 0
    if rep["status"] != "PASS":
        raise PermissionError(f"CALIBRATION_AND_PACKAGE validation is {rep['status']}")
    if a.engineering_dcal_units:
        appr_id = "ENGINEERING_REHEARSAL_NO_APPROVAL"
    else:
        VA.check_approval(Path(a.approval), stage="P8_6_CALIBRATION", validation_digest=rep["digest"]); appr_id = _sha(Path(a.approval))
    binding = _binding(prep)
    snap = FC.load_snapshot(Path(full["full_snapshot_path"])) if not a.engineering_dcal_units else FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    dcal = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in dcal_units}
    task_of = {u: _task_of(u) for u in dcal}
    fits = []                                                     # the five final replicates: P8.2 r0/r1 + P8.3 r2..r4 of the winner
    for st_ in ("P8_2_NUMERIC", "P8_3_SEED"):
        for r in _load_schedule(root, st_)["fits"]:
            if r["candidate_id"] == cfg["candidate_id"] and str(r["numeric_portfolio_id"]) == str(cfg["numeric_portfolio_id"]):
                fits.append(dict(r, _stage=st_))
    if sorted(int(r["replicate_id"]) for r in fits) != [0, 1, 2, 3, 4]:
        raise RuntimeError(f"winner replicates incomplete across P8_2_NUMERIC+P8_3_SEED: {sorted(int(r['replicate_id']) for r in fits)}")
    scorer_id, mode = cfg["scorer_id"], cfg["scoring_mode"]
    weights, refs, cals, scorers_k, prov, cal_full = {}, {}, {}, {}, {}, {}
    dim = int(next(iter(dcal.values()))[0].source_embedding_unit.shape[1])
    support = json.loads(a.support_override) if a.support_override else None
    cells_seen = {}
    for row in fits:
        fit_dir = root / "stages" / row["_stage"] / "fits" / OR.fit_dir_name(row["fit_id"])
        rec = json.loads((fit_dir / "RUN_RECORD.json").read_text())
        job = OR._job_from_record(row, rec, prep["device"])
        cells_seen[int(row["replicate_id"])] = job.cell                 # realized cell (h / z / rank / dropout from the portfolio), identical across the five replicates
        model = DR.build_model(job, dim).to(prep["device"]); sd = torch.load(fit_dir / "best.pt", map_location="cpu", weights_only=True)["model"]; model.load_state_dict(sd)
        k = int(row["replicate_id"]); weights[k] = sd
        z, roles, meta = DD.load_reference(fit_dir); refs[k] = {"z": z, "rows": meta}
        scorer = DD.scorers_from_reference(fit_dir, scorer_ids=(scorer_id,), role_support_min=(int(a.role_support_override) if a.role_support_override else None))[scorer_id]
        cal = CA.semantic_calibration(model, job.cell.relation, scorer, dcal, task_of, prep["device"], support_min=support)
        cals[k] = {"arrays": cal["arrays"], "manifest": dict(cal["manifest"], digest=CA.calibration_digest(cal), in_bank_clean_alert=CA.clean_alert_rate(cal, "SEM"))}
        cal_full[k] = cal
        scorers_k[k] = scorer
        prov[k] = {"fit_id": row["fit_id"], "stage": row["_stage"], "weights_sha256": rec["selected_checkpoint_and_model_artifact_uri"]["weights_sha256"], "updates": rec["fit_summary"]["updates"], "budget_line": rec["method_and_budget_line"]["budget_line"]}
    flow_ref = None
    if mode == "DUAL":
        fit_views = {u: FC.load_unit_views(Path(binding["feature_cache_dir"]) / f"{u}.pt") for u in binding["optimizer_unit_ids"]}
        flow_ref = CA.flow_reference(fit_views, {u: _task_of(u) for u in fit_views})
        fc = CA.flow_calibration(flow_ref, dcal, task_of); flow_ref["manifest"]["calibration_rows"] = fc["rows"]
        for k in cals:
            cals[k]["manifest"]["in_bank_clean_alert_dual"] = CA.clean_alert_rate(cal_full[k], "DUAL", fc)
    if len({dataclasses.asdict(c) and json.dumps(dataclasses.asdict(c), sort_keys=True, default=str) for c in cells_seen.values()}) != 1:
        raise RuntimeError("the five winner replicates do not share one realized cell configuration")
    winner_cell = next(iter(cells_seen.values()))                     # 2026-09-19: the package must carry the REALIZED cell (NP08 is the LARGE h512/z256 profile), not the BASE-profile default
    policy = CA.scoring_policy(scorer_id=scorer_id, mode=mode, relation=winner_cell.relation)
    pkg = root / "package"
    digests = PK.write_package(pkg, model_config={"candidate_id": cfg["candidate_id"], "numeric_portfolio_id": cfg["numeric_portfolio_id"], "cell": dataclasses.asdict(winner_cell) | {"readouts": list(winner_cell.readouts)},
                                                  "status": ("ENGINEERING_PACKAGE_NOT_A_P8_RESULT" if a.engineering_dcal_units else "P8_FINAL")},
                               weights_by_replicate=weights, encoder_spec=binding["encoder_identity"], projection_contract={"semantic_input": "unit=l2_of_raw", "encoder_spec_hash": binding["encoder_identity"]["spec_hash"], "relation": policy["relation"]},
                               p5_role_vocabulary=list(C.ROLE_VOCABULARY), semantic_reference_by_replicate=refs, flow_reference=flow_ref, calibration_by_replicate=cals, scorer_by_replicate=scorers_k,
                               scoring_policy=policy, lock_text=Path(prep["lock_path"]).read_text(), fit_provenance={"replicates": prov, "dcal_units": dcal_units, "approval": appr_id, "validation_digest": rep["digest"]},
                               metrics_dev={"selection": sel, "selector_rows_winner": [r for r in rows if r["candidate_id"] == cfg["candidate_id"]]})
    ver = PK.verify_package(pkg)
    loaded = PK.LoadedPackage(pkg)
    rt = PK.deployment_decisions(loaded, next(iter(dcal.values())), prep["device"])
    (root / "PACKAGE_ROUNDTRIP.json").write_text(json.dumps({"n_rows": len(rt), "n_scorable": sum(d["scorable"] for d in rt), "verify": ver, "files": len(digests)}, indent=1, default=str))
    print(json.dumps({"package": str(pkg), "verify_ok": ver["ok"], "files": len(digests), "roundtrip_rows": len(rt), "mode": mode, "scorer": scorer_id}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--scope", default="INTERIM_DFIT_CLEAN"); p.add_argument("--binding", required=True); p.add_argument("--validation", required=True)
    p.add_argument("--approval", required=True); p.add_argument("--numeric", default=str(REPO / "configs/phase2/p8/numeric_portfolios.json")); p.add_argument("--baseline-numeric", default=str(REPO / "configs/phase2/p8/baseline_numeric.json"))
    p.add_argument("--out", required=True); p.add_argument("--device", default="cuda:0"); p.add_argument("--split", default=str(REPO / "configs/phase2/task_split_successor_v4.json"))
    p.add_argument("--engineering-folds", type=int, default=2); p.add_argument("--engineering-tasks-per-fold", type=int, default=3); p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("train"); p.add_argument("--root", required=True); p.add_argument("--stage", required=True); p.add_argument("--concurrency", type=int, default=0); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only", default=None, help="comma-separated candidate ids or fit ids to materialise (engineering rehearsal / targeted re-run)")
    p.add_argument("--threads", type=int, default=2); p.add_argument("--full-search", default=None); p.add_argument("--engineering-cap", type=int, default=0, help="ENGINEERING_SMOKE fits with this successful-update cap (<=100); never quota fits"); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("collect"); p.add_argument("--root", required=True); p.add_argument("--stage", required=True); p.set_defaults(fn=cmd_collect)
    p = sub.add_parser("evaluate"); p.add_argument("--root", required=True); p.add_argument("--stage", required=True); p.add_argument("--full-search", required=True); p.add_argument("--combine-with", default=None)
    p.add_argument("--support-override", default=None, help='ENGINEERING only: JSON {"score_rows":..,"episodes":..,"tasks":..}'); p.add_argument("--role-support-override", default=None); p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("select"); p.add_argument("--root", required=True); p.add_argument("--stage", required=True); p.set_defaults(fn=cmd_select)
    p = sub.add_parser("next"); p.add_argument("--root", required=True); p.add_argument("--after", default=None, help="P8_1_CORE | P8_2_NUMERIC | P8_3_SEED (final MH selection -> ABLATION) | BASELINE"); p.add_argument("--baselines", action="store_true")
    p.add_argument("--engineering-continue", type=int, default=0, help="ENGINEERING only: continue with the top-K ranked rows even when nothing is eligible"); p.set_defaults(fn=cmd_next)
    p = sub.add_parser("comparators"); p.add_argument("--root", required=True); p.add_argument("--full-search", required=True); p.add_argument("--support-override", default=None); p.set_defaults(fn=cmd_comparators)
    p = sub.add_parser("report"); p.add_argument("--root", required=True); p.add_argument("--stage", required=True); p.set_defaults(fn=cmd_report)
    p = sub.add_parser("package"); p.add_argument("--root", required=True); p.add_argument("--full-search", required=True); p.add_argument("--test-summary", required=True); p.add_argument("--approval", default=None)
    p.add_argument("--validate-only", action="store_true"); p.add_argument("--engineering-dcal-units", default=None); p.add_argument("--engineering-continue", type=int, default=0)
    p.add_argument("--support-override", default=None); p.add_argument("--role-support-override", default=None); p.set_defaults(fn=cmd_package)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
