"""Stage orchestration: schedule rows -> job files -> queue -> run records -> D_dev metric rows -> selector step.

Every function is resumable (completed run records are skipped, evaluation output is rewritten from records) and
nothing here contains a numeric value: ratified portfolios arrive through the schedule rows, and the only other path
is the explicit engineering smoke rule (``engineering=`` forces ``budget_line = ENGINEERING_SMOKE`` and the update cap).
"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from . import queue as QU
from .cells import CellConfig
from .ddev import attach_flow, candidate_rows, evaluate_candidate, scorers_from_reference
from .driver import FitJob, NumericConfig, build_model
from .labels import LabelDataset
from .oof import aggregate_replicates
from .scorers import SCORER_IDS
from .selector import retain_eight, six_finalists, terminal
from .stages import REFIT_EPOCH_RULE, UnratifiedNumericError

ENGINEERING_MAX_UPDATES = 100
ENGINEERING_STUDY_MAX_UPDATES = 300      # RECIPE_VISIBILITY study (user 2026-09-17): engineering fits up to 300 updates, never counted, never selection
ENGINEERING_LONG_STUDY_MAX_UPDATES = 1200   # ONE fit above the study cap, user approval 2026-09-17 (one engineering fit above the cap approved); never counted, never selection
REFINEMENT_STUDY_MAX_UPDATES = 6000         # refinement study, user approval 2026-09-20 (refinements 1-5, fit through evaluation); full-length fits, never counted, never selection
ENGINEERING_LINES = ("ENGINEERING_SMOKE", "ENGINEERING_STUDY", "ENGINEERING_LONG_STUDY", "REFINEMENT_STUDY")


def fit_dir_name(fit_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", fit_id)


def materialize(schedule: Dict[str, Any], *, data_spec: Dict[str, Any], out_root: Path, device: str, fit_tasks: Sequence[int],
                monitor_tasks: Sequence[int], engineering: Optional[Dict[str, Any]] = None, governance: Optional[Dict[str, Any]] = None) -> Dict[str, List[Path]]:
    """Write one job file per schedule row. ``engineering`` = {"numeric": NumericConfig, "max_updates": <=100} is the only
    way to run rows whose numeric is not ratified; those jobs are stamped ENGINEERING_SMOKE and never count.
    ``governance`` (production) = {"purpose", "parent_experiment_id", "input_dataset_versions", "data_identity", "code_digest",
    "numeric_source", "approval_id", "approval_path", "lock_path", "lock_sha256", "snapshot_path", "split_path"}; it is copied
    into every FitJob and into the job file for the worker-side verifier."""
    out_root = Path(out_root)
    jobs_dir, fits_dir = out_root / "jobs", out_root / "fits"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    unresolved = [r["fit_id"] for r in schedule["fits"] if not isinstance(r.get("numeric"), dict)]
    if unresolved and engineering is None:
        raise UnratifiedNumericError(f"{len(unresolved)} rows carry unratified numeric placeholders (first: {unresolved[0]}); "
                                     "ratify numeric_portfolios.json or declare an engineering smoke")
    eng = engineering or {}
    if eng.get("refinement"):
        if not isinstance(eng["refinement"], str) or "2026-09-20" not in eng["refinement"]:
            raise ValueError("REFINEMENT_STUDY: the job must carry the user's dated (2026-09-20) approval text")
        study_cap = REFINEMENT_STUDY_MAX_UPDATES
    elif eng.get("long_study"):
        if not isinstance(eng["long_study"], str) or "2026-09-17" not in eng["long_study"] or len(schedule["fits"]) != 1:
            raise ValueError("ENGINEERING_LONG_STUDY: exactly one fit, carrying the user's dated approval text")
        study_cap = ENGINEERING_LONG_STUDY_MAX_UPDATES
    else:
        study_cap = ENGINEERING_STUDY_MAX_UPDATES if eng.get("study") else ENGINEERING_MAX_UPDATES
    if engineering is not None and (engineering.get("max_updates") is None or engineering["max_updates"] > study_cap):
        raise ValueError(f"engineering smoke needs max_updates <= {study_cap}")
    pending, done = [], []
    for row in schedule["fits"]:
        if isinstance(row.get("numeric"), dict):
            numeric = NumericConfig(**dict(row["numeric"], origin=str(row["numeric_portfolio_id"])))
            budget_line, max_updates = row["budget_line"], None
        else:
            numeric, budget_line, max_updates = engineering["numeric"], "ENGINEERING_SMOKE", int(engineering["max_updates"])
        if engineering is not None:                                   # engineering never counts, even with a ratified numeric
            budget_line = "REFINEMENT_STUDY" if engineering.get("refinement") else ("ENGINEERING_LONG_STUDY" if engineering.get("long_study") else ("ENGINEERING_STUDY" if engineering.get("study") else "ENGINEERING_SMOKE"))
            max_updates = int(engineering["max_updates"])
        if row.get("epochs_fixed") is not None:
            numeric = replace(numeric, epochs_max=int(row["epochs_fixed"]), patience=10 ** 9, eval_every=10 ** 9)
        g = dict(governance or {})
        job = FitJob(fit_id=row["fit_id"], candidate_id=row["candidate_id"], stage=row["stage"], replicate_id=int(row["replicate_id"]),
                     numeric=numeric, seeds=dict(row["seeds"]), fit_tasks=[int(t) for t in row.get("fit_tasks", fit_tasks)],
                     monitor_tasks=[int(t) for t in row.get("monitor_tasks", monitor_tasks)],
                     group="BASELINE" if row.get("baseline_family") else "MH", budget_line=budget_line, device=device, max_updates=max_updates,
                     ablation=row.get("ablation"), baseline_family=row.get("baseline_family"), epoch_rule=row.get("epoch_rule", "MONITOR_PATIENCE"),
                     purpose=("ENGINEERING" if engineering is not None else g.get("purpose", "ENGINEERING")),
                     parent_experiment_id=g.get("parent_experiment_id", "UNBOUND"), input_dataset_versions=dict(g.get("input_dataset_versions") or {}),
                     data_identity=dict(g.get("data_identity") or {}), code_digest=g.get("code_digest", "UNBOUND"), numeric_source=dict(g.get("numeric_source") or {}),
                     approval_id=g.get("approval_id", "UNBOUND"), family_params=dict(row.get("family_params") or {}))
        fit_dir = fits_dir / fit_dir_name(row["fit_id"])
        rec = fit_dir / "RUN_RECORD.json"
        if rec.is_file() and json.loads(rec.read_text(encoding="utf-8"))["status_and_attempts"]["status"] == "COMPLETED":
            done.append(fit_dir)
            continue
        jf = jobs_dir / (fit_dir_name(row["fit_id"]) + ".json")
        gov_paths = {k: str(v) for k, v in (governance or {}).items() if k in ("approval_path", "lock_path", "lock_sha256", "snapshot_path", "split_path")}
        jf.write_text(json.dumps({"fit_job": dataclasses.asdict(job), "data": dict(data_spec), "governance": gov_paths, "out_dir": str(fit_dir)}, indent=1), encoding="utf-8")
        pending.append(jf)
    return {"pending": pending, "completed": done}


def run_stage(job_files: Sequence[Path], *, concurrency: int, python: str = sys.executable, extra_env: Optional[Dict[str, str]] = None,
              log_dir: Optional[Path] = None, ledger_path: Optional[Path] = None, halt_file: Optional[Path] = None) -> Dict[str, Dict]:
    if not job_files:
        return {}
    return QU.run_queue(list(job_files), concurrency=concurrency, python=python, extra_env=extra_env, log_dir=log_dir, ledger_path=ledger_path, halt_file=halt_file)


def collect(schedule: Dict[str, Any], out_root: Path) -> Dict[str, Any]:
    records, summary = {}, {"COMPLETED": 0, "TECHNICAL_BLOCKED": 0, "RUNNING": 0, "MISSING": 0}
    for row in schedule["fits"]:
        rec = Path(out_root) / "fits" / fit_dir_name(row["fit_id"]) / "RUN_RECORD.json"
        if rec.is_file():
            r = json.loads(rec.read_text(encoding="utf-8"))
            records[row["fit_id"]] = r
            summary[r["status_and_attempts"]["status"]] = summary.get(r["status_and_attempts"]["status"], 0) + 1
        else:
            records[row["fit_id"]] = None
            summary["MISSING"] += 1
    return {"records": records, "summary": summary, "quota_fits": sum(1 for r in records.values() if r and r.get("fit_summary", {}).get("counts_toward_p8_quota"))}


def _job_from_record(row: Dict[str, Any], rec: Dict[str, Any], device: str) -> FitJob:
    rc = rec["realized_config"]
    return FitJob(fit_id=rec["run_id"], candidate_id=row["candidate_id"], stage=row["stage"], replicate_id=int(row["replicate_id"]),
                  numeric=NumericConfig(**rc["numeric"]), seeds=dict(rec["derived_seed"]), fit_tasks=list(rc["fit_tasks"]), monitor_tasks=list(rc["monitor_tasks"]),
                  device=device, ablation=rc.get("ablation"), baseline_family=rc.get("baseline_family"), family_params=dict(rc.get("family_params") or {}),
                  purpose=(rec.get("method_and_budget_line") or {}).get("purpose", "ENGINEERING"))


def _expected_candidates(row: Dict[str, Any]) -> List[str]:
    """Candidate ids one schedule row produces in the evaluator (review F04 ExpectedFitManifest): the MH cell (with its
    ablation tag), or the native comparator's primary + its extensions."""
    cand = row["candidate_id"] + (f"|ABL:{row['ablation']}" if row.get("ablation") else "")
    fam = row.get("baseline_family")
    if fam == "NATIVE_BLINDGUARD":
        return [cand, cand + "|EXT:FLOW", cand + "|EXT:ROLE_BANK"]
    if fam == "NATIVE_G_SAFEGUARD":
        return [cand, cand + "|EXT:FLOW"]
    return [cand]


def evaluate_stage(schedule: Dict[str, Any], out_root: Path, *, ddev_views: Mapping[str, Sequence[AgentRoundGraphViewV2]], labels: LabelDataset,
                   fold_map: Dict[str, Any], device: str, scorer_ids: Sequence[str] = SCORER_IDS, modes: Sequence[str] = ("SEM", "DUAL"),
                   support_min: Optional[Dict[str, int]] = None, flow_index: Optional[Mapping] = None, out_path: Optional[Path] = None,
                   scorer_role_support_min: Optional[int] = None, episode_tags: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Score every COMPLETED fit of the stage on the D_dev views, evaluate OOF, and aggregate replicates into selector rows.
    ``episode_tags`` (evaluator-side consensus tags per D_dev unit) splits the clean FPR into high / low consensus episodes.

    Routing (review F01, 2026-09-14): the namespace comes from the row's method identity (``baseline_family`` -> COMPARATOR),
    never from the stage name. NATIVE_G_SAFEGUARD is scored by its own sigmoid (GS_SIGMOID); NATIVE_BLINDGUARD by its own
    Eq.(7) contextual score at every checkpoint (BG_EQ7_CONTEXTUAL, ``adapt_bg_per_checkpoint_v2`` + ``score_bg``);
    their DUAL rows are reported as ``<method>|EXT:FLOW`` and BlindGuard's encoder under our role-conditioned reference
    scorers as ``NATIVE_BLINDGUARD|EXT:ROLE_BANK``. The native primary is never replaced by an extension.
    The output carries the ExpectedFitManifest and the technical exclusions of the stage (review F04) so that a
    configuration with no completed replicate stays visible as PENDING instead of vanishing.
    ``support_min`` / ``scorer_role_support_min`` are ENGINEERING overrides of the registered minima and are echoed."""
    from .comparators import NATIVE_SCORER_IDS, rows_from_score_records
    dim = int(next(iter(ddev_views.values()))[0].source_embedding_unit.shape[1])
    metric_rows, skipped, expected, exclusions = [], [], [], []
    views_by_id = {v.view_id: (u, v) for u in ddev_views for v in ddev_views[u]}
    for row in schedule["fits"]:
        namespace = "COMPARATOR" if row.get("baseline_family") else "P8J1"
        for cand in _expected_candidates(row):
            expected.append({"candidate_id": cand, "architecture_id": row["architecture_id"], "numeric_portfolio_id": str(row["numeric_portfolio_id"]),
                             "replicate_id": int(row["replicate_id"]), "namespace": namespace, "fit_id": row["fit_id"]})
        fit_dir = Path(out_root) / "fits" / fit_dir_name(row["fit_id"])
        rec_path = fit_dir / "RUN_RECORD.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else None
        status = rec["status_and_attempts"]["status"] if rec else "MISSING"
        if status != "COMPLETED":
            skipped.append({"fit_id": row["fit_id"], "reason": ("MISSING" if rec is None else f"NOT_COMPLETED:{status}")})
            if status == "TECHNICAL_BLOCKED":
                why = next((a.get("kind") for a in reversed(rec["status_and_attempts"].get("attempts", [])) if a.get("kind") not in ("STARTED", "RUNNING")), "TECHNICAL_BLOCKED")
                for cand in _expected_candidates(row):
                    exclusions.append({"candidate_id": cand, "numeric_portfolio_id": str(row["numeric_portfolio_id"]), "replicate_id": int(row["replicate_id"]),
                                       "fit_id": row["fit_id"], "reason": str(why)})
            continue
        weights_sha = rec["selected_checkpoint_and_model_artifact_uri"]["weights_sha256"]
        fam = row.get("baseline_family")
        if rec.get("family") == "NATIVE_G_SAFEGUARD":                    # supervised comparator: native sigmoid score, no truth on the score path
            from mhguard.view_v2.models_v2 import GSafeguardPaperPort
            from mhguard.view_v2.scoring import score_gs
            rcfg = rec["realized_config"]
            gmodel = GSafeguardPaperPort(dim=dim, hidden=int(rcfg["hidden"]), heads=int(rcfg["heads"]), layers=int(rcfg["layers"]), dropout=float(rcfg["dropout"])).to(device)
            gmodel.load_state_dict(torch.load(fit_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
            t0 = time.time()
            recs = [score_gs(gmodel, v, device) for u in sorted(ddev_views) for v in ddev_views[u]]
            rows = rows_from_score_records(recs, views_by_id, labels, method_id="NATIVE_G_SAFEGUARD", replicate_id=int(row["replicate_id"]),
                                           numeric_id=str(row["numeric_portfolio_id"]), scorer_id=NATIVE_SCORER_IDS["NATIVE_G_SAFEGUARD"])
            if flow_index is not None:
                for rs in rows.values():
                    attach_flow(rs, flow_index)
            mr = evaluate_candidate(rows, fold_map, modes=modes, support_min=support_min, latency_seconds=time.time() - t0, episode_tags=episode_tags)
            for m in mr:
                m["fit_id"], m["stage"], m["weights_sha256"], m["namespace"] = row["fit_id"], row["stage"], weights_sha, "COMPARATOR"
                m["n_rows"] = len(next(iter(rows.values())))
                if m["scoring_mode"] == "DUAL":
                    m["candidate_id"] = "NATIVE_G_SAFEGUARD|EXT:FLOW"
            metric_rows += mr
            continue
        job = _job_from_record(row, rec, device)
        model = build_model(job, dim).to(device)
        model.load_state_dict(torch.load(fit_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
        cand = row["candidate_id"] + (f"|ABL:{row['ablation']}" if row.get("ablation") else "")
        if fam == "NATIVE_BLINDGUARD":                                   # native primary: Eq.(7) contextual cosine at every checkpoint
            from mhguard.view_v2 import adapters as AD
            from mhguard.view_v2.scoring import score_bg
            t0 = time.time()
            recs = [score_bg(model, AD.adapt_bg_per_checkpoint_v2(v), v, device) for u in sorted(ddev_views) for v in ddev_views[u]]
            rows = rows_from_score_records(recs, views_by_id, labels, method_id=cand, replicate_id=int(row["replicate_id"]),
                                           numeric_id=str(row["numeric_portfolio_id"]), scorer_id=NATIVE_SCORER_IDS["NATIVE_BLINDGUARD"])
            if flow_index is not None:
                for rs in rows.values():
                    attach_flow(rs, flow_index)
            mr = evaluate_candidate(rows, fold_map, modes=modes, support_min=support_min, latency_seconds=time.time() - t0, episode_tags=episode_tags)
            for m in mr:
                m["fit_id"], m["stage"], m["weights_sha256"], m["namespace"] = row["fit_id"], row["stage"], weights_sha, "COMPARATOR"
                m["n_rows"] = len(next(iter(rows.values())))
                if m["scoring_mode"] == "DUAL":
                    m["candidate_id"] = cand + "|EXT:FLOW"
            metric_rows += mr
            cand = cand + "|EXT:ROLE_BANK"                              # the same weights under our reference-bank scorers: an extension, reported as such
        t0 = time.time()
        scorers = scorers_from_reference(fit_dir, seed=int(job.seeds.get("model_initialization", 0)) % (2 ** 31), scorer_ids=scorer_ids,
                                         role_support_min=scorer_role_support_min)
        t_ref = time.time() - t0
        timing: Dict[str, Any] = {}
        rows = candidate_rows(candidate_id=cand, architecture_id=row["architecture_id"], replicate_id=int(row["replicate_id"]),
                              numeric_portfolio_id=str(row["numeric_portfolio_id"]), model=model, relation=job.cell.relation, scorers=scorers,
                              views_by_unit=ddev_views, labels=labels, device=device, namespace=namespace, family=job.baseline_family, timing=timing)
        if flow_index is not None:
            for rs in rows.values():
                attach_flow(rs, flow_index)
        mr = evaluate_candidate(rows, fold_map, modes=modes, support_min=support_min, latency_seconds=None, episode_tags=episode_tags)
        got = {(m["scorer_id"], m["scoring_mode"]) for m in mr}
        want = {(sid, mode) for sid in scorer_ids for mode in modes}
        if got != want:                                                 # every fit must yield every registered scorer x mode row (closure per fit)
            raise RuntimeError(f"{row['fit_id']}: scorer/mode rows incomplete: missing {sorted(want - got)}, extra {sorted(got - want)}")
        for m in mr:
            m["fit_id"], m["stage"], m["weights_sha256"], m["namespace"] = row["fit_id"], row["stage"], weights_sha, namespace
            m["n_rows"] = len(next(iter(rows.values())))
            m["latency_components"] = {"reference_fit_seconds_all_scorers": t_ref, "encode_seconds": timing.get("encode_seconds"),
                                       "scorer_seconds": timing.get("scorer_seconds", {}).get(m["scorer_id"])}
            m["latency"] = float((timing.get("encode_seconds") or 0.0) + (timing.get("scorer_seconds", {}).get(m["scorer_id"]) or 0.0))
        metric_rows += mr
    selector_rows = aggregate_replicates(metric_rows, expected=expected, excluded=exclusions)
    namespaces = sorted({e["namespace"] for e in expected})
    out = {"schema": "mhguard-p8j1-stage-evaluation-v2", "stage": schedule["stage"], "schedule_digest": schedule.get("schedule_digest"),
           "fold_map_digest": fold_map["digest"], "fold_map_purpose": fold_map.get("purpose"), "namespace": (namespaces[0] if len(namespaces) == 1 else namespaces),
           "namespace_rule": "PER_ROW_FROM_METHOD_IDENTITY", "modes": list(modes),
           "scorer_ids": list(scorer_ids), "support_override": support_min, "scorer_role_support_override": scorer_role_support_min,
           "n_metric_rows": len(metric_rows), "skipped": skipped, "expected_manifest": expected, "exclusions": exclusions,
           "metric_rows": metric_rows, "selector_rows": selector_rows}
    if out_path is not None:
        Path(out_path).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def advance(stage: str, selector_rows: Sequence[dict]) -> Dict[str, Any]:
    if stage == "P8_1_CORE":
        return retain_eight(selector_rows)
    if stage == "P8_2_NUMERIC":
        return six_finalists(selector_rows)
    if stage == "P8_3_SEED":                      # user 2026-09-14: final selection over the five P8.2+P8.3 replicates (P8.4 refit superseded)
        return terminal(selector_rows)
    if stage == "P8_4_REFIT":
        raise ValueError("P8_4_REFIT is superseded (2026-09-14): select after P8_3_SEED")
    raise ValueError(f"no selection step after stage {stage}")


def finalists_from_rows(selector_rows: Sequence[dict], finalist_ids: Sequence[str], numeric_lookup: Mapping[Any, Optional[dict]]) -> List[dict]:
    """Turn 'candidate|portfolio' finalist ids into schedule inputs with their ratified numeric. The lookup is keyed by the
    composite (architecture, portfolio) — as a tuple or "arch|pid" string — so per-architecture overrides resolve correctly."""
    out = []
    for fid in finalist_ids:
        cid, pid = fid.rsplit("|", 1)
        num = numeric_lookup.get((cid, pid), numeric_lookup.get(f"{cid}|{pid}"))
        out.append({"candidate_id": cid, "numeric_portfolio_id": pid, "numeric": num})
    return out


def stage_manifest(schedule: Dict[str, Any], collected: Dict[str, Any], out_root: Path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    m = {"schema": "mhguard-p8j1-stage-manifest-v1", "stage": schedule["stage"], "schedule_digest": schedule.get("schedule_digest"), "n_fits": schedule.get("n_fits", len(schedule["fits"])),
         "summary": collected["summary"], "fits_toward_p8_quota": collected["quota_fits"], "created_at": time.time(), **(extra or {})}
    (Path(out_root) / f"STAGE_{schedule['stage']}_MANIFEST.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
    return m


def refit_epochs(records: Mapping[str, Optional[Dict[str, Any]]], candidate_id: str, numeric_portfolio_id: Optional[str] = None) -> Dict[str, Any]:
    """P8.4 epoch count for one finalist: max of best_epoch over every COMPLETED replicate of that candidate (and portfolio
    when given) + 1. User rule 2026-09-13: seeds 0/1/2 best at 7/11/14 -> refit 15 epochs."""
    best = {}
    for fit_id, rec in records.items():
        if not rec or rec["status_and_attempts"]["status"] != "COMPLETED":
            continue
        if rec.get("schema") == "mhguard-p8-gs-run-record-v1":                       # native G supervised record (gs_fit)
            cand, pid = rec.get("family"), rec.get("config_id")
        else:
            cand, pid = rec["stage_and_candidate_id"]["candidate_id"], rec["realized_config"]["numeric"].get("origin")
        if cand != candidate_id:
            continue
        if numeric_portfolio_id is not None and pid != numeric_portfolio_id:
            continue
        best[fit_id] = int(rec["selected_checkpoint_and_model_artifact_uri"]["best_epoch"])
    if not best:
        raise ValueError(f"no completed replicate for {candidate_id}")
    return {"epochs": max(best.values()) + 1, "best_epoch_by_fit": best, "rule": REFIT_EPOCH_RULE, "n_replicates": len(best)}
