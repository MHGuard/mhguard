#!/usr/bin/env python
"""Rerunnable entrypoint: collection verification and pre-Migration relation
evidence (M0-M3 measurements, M4 routing audit, role-reconstruction diagnostics)
over the EFD V2 clean episodes: OLD10, NEW30 and ALL40.  Report-only: no
provider/API/network call, no episode re-run, no write into any batch root.

  python scripts/phase2/run_efd_relation_evidence.py \
      --old-root results/phase2/efd_v2_pilot/live_batch_20260905T144803Z \
      --new-root results/phase2/efd_v2_pilot/role_placement_additional30_20260906 \
      --minilm-run-dir results/phase2/efd_v2_pilot/role_reconstruction_ba_20260905T170744Z \
      --plan configs/phase2/efd_relation_additional30_20260906.json \
      --resolved-plan .research/local/context/P4_P11_SPLIT_V4_SUCCESSOR_DRAFT_V1/EFD_RELATION_ADDITIONAL30_RESOLVED_20260906.json \
      --out results/phase2/efd_v2_pilot/utterance_recipient_relation_validation_<UTC> [--reps 10000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

REPO = Path(__file__).resolve().parents[2]
for rel in ("src", "src/phase2", "scripts/phase2"):
    p = str(REPO / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from efd_v2 import relation_evidence as RE  # noqa: E402
from efd_v2 import relation_m1 as M1  # noqa: E402
from efd_v2 import relation_m2 as M2  # noqa: E402
from efd_v2 import role_reconstruction_ba as R  # noqa: E402
from efd_v2 import routing_diagnostics as RD  # noqa: E402
from efd_v2.relation_report import write_report  # noqa: E402

PLAN_LOCK = REPO / ".research/local/context/EFD_V2_PILOT_20260905/RELATION_EVIDENCE_ANALYSIS_PLAN_LOCK_V1.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(path: Path, obj) -> str:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    return _sha(path)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- role reconstruction with cells
def loto_with_cells(rows, unit, dmat, tasks, G, text_disjoint=False):
    """s6_common.loto semantics with the cell attached to every profile (for the
    hierarchical task-macro); overall BA is asserted equal to the P3-A function."""
    usable = [r for r in rows if r[unit].get("state") == "OK"]
    profiles = []
    for held in tasks:
        ref = G.RoleReference([{"role": r["role"], "vec": r[unit]["vec"], "group": r["cell"], "gid": r.get("gid")}
                               for r in usable if r["task"] != held], dmat)
        index = defaultdict(set)
        if text_disjoint:
            for r in usable:
                if r["task"] == held:
                    continue
                for c in r.get("content", ()):
                    index[c].add(r["gid"])
        for r in [r for r in usable if r["task"] == held]:
            excl = set()
            if text_disjoint:
                for c in r.get("content", ()):
                    excl |= index.get(c, set())
            d = ref.distances(r[unit]["vec"], exclude_group=r["cell"], exclude_gids=excl or None)
            if any(v["state"] != "OK" for v in d.values()):
                continue
            m = G.margin_of(d, r["role"])
            profiles.append({"true": r["role"], "pred": m["predicted_role"], "task": held, "cell": r["cell"], "cp": r["cp"]})
    return profiles


def macro_from_profiles(profiles, G, tasks=None, reps: int = 10000) -> dict:
    by_cell = defaultdict(list)
    task_of = {}
    for p in profiles:
        by_cell[p["cell"]].append((p["true"], p["pred"]))
        task_of[p["cell"]] = p["task"]
    ep_ba = {c: G.balanced_accuracy(v) for c, v in by_cell.items()}
    by_task = defaultdict(list)
    for c, ba in ep_ba.items():
        if ba is not None:
            by_task[task_of[c]].append(ba)
    task_ba = {t: float(np.mean(v)) for t, v in by_task.items()}
    from efd_v2 import lexical_role_reconstruction as LX
    boot = LX.task_cluster_bootstrap(profiles, sorted(set(tasks or task_of.values())), reps, R.SEED, G) if profiles else None
    return {"per_episode_BA": ep_ba, "per_task_BA_episode_equal": task_ba,
            "task_macro_BA": float(np.mean(list(task_ba.values()))) if task_ba else None,
            "pooled_BA": G.balanced_accuracy([(p["true"], p["pred"]) for p in profiles]),
            "pooled_BA_task_bootstrap_ci95": boot["ci95_task_bootstrap"] if boot else None,
            "pooled_BA_jackknife_range": boot["jackknife_leave_one_task_out_range"] if boot else None}


def role_reconstruction(episodes, tasks, mods, emb, reps: int) -> dict:
    G, C, S = mods["G"], mods["C"], mods["S"]
    out = {"semantic": R.run_semantic(episodes, mods, emb, reps, tasks=tasks),
           "flow": {"P3A_OFFER_SURFACE__ALL_DELIVERIES": R.run_flow(episodes, mods, reps, opportunity="P3A_OFFER_SURFACE", initiation="ALL_DELIVERIES", tasks=tasks),
                    "TOPOLOGY_SLOTS__ALL_DELIVERIES": R.run_flow(episodes, mods, reps, opportunity="TOPOLOGY_SLOTS", initiation="ALL_DELIVERIES", tasks=tasks),
                    "TOPOLOGY_SLOTS__CONTACT_CHOICE_ONLY": R.run_flow(episodes, mods, reps, opportunity="TOPOLOGY_SLOTS", initiation="CONTACT_CHOICE_ONLY", tasks=tasks)},
           "schedule": R.run_schedule(episodes, mods, reps, tasks=tasks), "macro": {}}
    # hierarchical macro (episode -> task -> overall) on the same rows, consistency-checked against the pooled BA
    for variant in ("RAW", "DESCRIPTOR_SCRUB", "AGGRESSIVE_SCRUB"):
        rows, _, _ = R.semantic_rows(episodes, variant, emb, S)
        prof = loto_with_cells(rows, "history", G.cosine_distance_matrix, tasks, G)
        m = macro_from_profiles(prof, G, tasks, reps)
        m["pooled_matches_run_semantic"] = abs(m["pooled_BA"] - out["semantic"]["variants"][variant]["loto_history"]["overall_balanced_accuracy"]) < 1e-12
        out["macro"][f"semantic_{variant}"] = m
    for key, (opp, ini) in {"P3A_OFFER_SURFACE__ALL_DELIVERIES": ("P3A_OFFER_SURFACE", "ALL_DELIVERIES"),
                            "TOPOLOGY_SLOTS__ALL_DELIVERIES": ("TOPOLOGY_SLOTS", "ALL_DELIVERIES"),
                            "TOPOLOGY_SLOTS__CONTACT_CHOICE_ONLY": ("TOPOLOGY_SLOTS", "CONTACT_CHOICE_ONLY")}.items():
        rows, _ = R.flow_rows(episodes, G, opportunity=opp, initiation=ini)
        prof = loto_with_cells(rows, "history", G.js_distance_matrix, tasks, G)
        m = macro_from_profiles(prof, G, tasks, reps)
        m["pooled_matches_run_flow"] = abs(m["pooled_BA"] - out["flow"][key]["loto_history"]["overall_balanced_accuracy"]) < 1e-12
        out["macro"][f"flow_{key}"] = m
    rows, _, _ = R.schedule_rows(episodes)
    prof = loto_with_cells(rows, "history", R.euclidean_matrix, tasks, G)
    m = macro_from_profiles(prof, G, tasks, reps)
    m["pooled_matches_run_schedule"] = abs(m["pooled_BA"] - out["schedule"]["loto"]["overall_balanced_accuracy"]) < 1e-12
    out["macro"]["schedule"] = m
    return out


# ----------------------------------------------------------------------------- population analysis
def analyse_population(name, episodes, mods, emb, reps, acl_cfg, plan_rows, out_dir, do_m2: bool = True) -> dict:
    G = mods["G"]
    loadable = [e for e in episodes if e.get("loadable")]
    failed = [e for e in episodes if not e.get("loadable")]
    tasks = sorted({e["task_id"] for e in loadable})
    log(f"{name}: {len(loadable)} loadable episodes, {len(failed)} not loadable, {len(tasks)} tasks")
    res: dict = {"population": name, "n_episodes_planned_or_found": len(episodes), "n_loadable": len(loadable),
                 "not_loadable": [{k: e.get(k) for k in ("label", "task_id", "status", "failure", "cost_usd", "provider_requests")} for e in failed],
                 "tasks": tasks, "episodes_per_task": dict(Counter(e["task_id"] for e in loadable))}
    res["verification"] = [RE.verify_episode(e, acl_cfg, plan_rows) for e in loadable]
    res["exchange"] = [RE.exchange_support(e) for e in loadable]
    res["m3"] = [RE.m3_decomposition(e) for e in loadable]
    res["flow_swap_invariance_examples"] = [x for e, ex in zip(loadable, res["exchange"]) for x in RE.flow_swap_invariance_examples(ex, e, G)][:4]
    log(f"{name}: verification/exchange/M3 done")
    res["role_reconstruction"] = role_reconstruction(loadable, tasks, mods, emb, reps)
    log(f"{name}: role reconstruction done")
    m1 = {}
    for unit in ("openings", "replies", "all"):
        rows = M1.build_rows(loadable, unit=unit)
        if unit == "openings":
            m1["openings_multi_role_RAW"] = M1.run_m1(rows, tasks, surface="RAW", eligibility="multi_role", reps=reps)
            m1["openings_multi_role_MASKED"] = M1.run_m1(rows, tasks, surface="ADDRESS_AND_ROLE_MASKED", eligibility="multi_role", reps=reps)
            share = M1.cross_task_text_sharing(rows)
            m1["cross_task_text_sharing"] = share
            if share["texts_shared_across_tasks"]:
                m1["openings_multi_role_RAW_TEXT_DISJOINT_TRAINING"] = M1.run_m1(rows, tasks, surface="RAW", eligibility="multi_role", reps=reps, text_disjoint_training=True)
            m1["openings_singleton_RAW"] = M1.run_m1(rows, tasks, surface="RAW", eligibility="singleton", reps=min(reps, 2000))
            m1["mask_coverage"] = M1.mask_coverage(rows)
        elif unit == "replies":
            m1["replies_all_RAW"] = M1.run_m1(rows, tasks, surface="RAW", eligibility="any", reps=min(reps, 2000))
        else:
            m1["all_deliveries_RAW"] = M1.run_m1(rows, tasks, surface="RAW", eligibility="any", reps=min(reps, 2000))
    for k, v in m1.items():
        if isinstance(v, dict) and "oof" in v:
            _dump(out_dir / f"M1_OOF_{name}_{k}.json", v.pop("oof"))
    res["m1"] = m1
    log(f"{name}: M1 done")
    res["routing"] = RD.run(loadable)
    res["routing"].pop("per_delivery", None)
    log(f"{name}: routing done")
    if do_m2:
        traces = []
        n_same = n_cross = 0
        for e, ex in zip(loadable, res["exchange"]):
            # one same-role unit (first (sender, checkpoint) pair) per episode, up to 6 episodes; one cross-role case per episode, up to 3
            seen_units = set()
            for case in ex["same_role_pairs"]:
                unit = (case["sender"], case["cp"])
                if unit in seen_units or n_same >= 6:
                    continue
                seen_units.add(unit)
                traces.append(M2.trace_case(e, case, emb, "same_role_C"))
                n_same += 1
                break
            for case in ex["cross_role_pairs"][:1]:
                if n_cross < 3:
                    traces.append(M2.trace_case(e, case, emb, "cross_role_B"))
                    n_cross += 1
        res["m2_traces"] = traces
        log(f"{name}: M2 traces {len(traces)}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-root", required=True)
    ap.add_argument("--new-root", default=None)
    ap.add_argument("--minilm-run-dir", required=True)
    ap.add_argument("--plan", default=str(REPO / "configs/phase2/efd_relation_additional30_20260906.json"))
    ap.add_argument("--resolved-plan", default=str(REPO / ".research/local/context/P4_P11_SPLIT_V4_SUCCESSOR_DRAFT_V1/EFD_RELATION_ADDITIONAL30_RESOLVED_20260906.json"))
    ap.add_argument("--approval", default=str(REPO / "configs/phase2/efd_relation_additional30_approval_20260906.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != "embedding_cache" for p in out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    shutil.copyfile(PLAN_LOCK, out / "PLAN_LOCK.json")
    mods = R.load_p3a_modules()
    G, S = mods["G"], mods["S"]
    acl_cfg, acl_sha = RD.load_acl()
    plan_rows = {}
    if Path(args.resolved_plan).is_file():
        for row in json.loads(Path(args.resolved_plan).read_text())["episodes"]:
            plan_rows[row["label"]] = row
    old = RE.load_population(Path(args.old_root), "OLD10")
    new = RE.load_population(Path(args.new_root), "NEW30") if args.new_root else []
    all_eps = old + new
    # embeddings: reuse the prior cache, add new strings (frozen encoder, offline)
    cache = out / "embedding_cache"
    cache.mkdir(exist_ok=True)
    prior = Path(args.minilm_run_dir) / "embedding_cache" / "emb.npz"
    if prior.is_file() and not (cache / "emb.npz").is_file():
        shutil.copyfile(prior, cache / "emb.npz")
    loadable_all = [e for e in all_eps if e.get("loadable")]
    emb, enc_info = R.embed_corpus(loadable_all, S, cache)
    log(f"embeddings ready: {enc_info}")
    results = {}
    results["OLD10"] = analyse_population("OLD10", old, mods, emb, args.reps, acl_cfg, plan_rows, out)
    if new:
        results["NEW30"] = analyse_population("NEW30", new, mods, emb, args.reps, acl_cfg, plan_rows, out)
        results["ALL40"] = analyse_population("ALL40", all_eps, mods, emb, args.reps, acl_cfg, plan_rows, out, do_m2=False)
    files = {}
    for name, res in results.items():
        files[f"RESULTS_{name}.json"] = _dump(out / f"RESULTS_{name}.json", res)
    # planned-vs-actual for the additional batch
    plan = json.loads(Path(args.plan).read_text()) if Path(args.plan).is_file() else None
    planned_labels = [r["label"] for r in plan_rows.values()] if plan_rows else []
    batch_summary = json.loads((Path(args.new_root) / "BATCH_SUMMARY.json").read_text()) if args.new_root and (Path(args.new_root) / "BATCH_SUMMARY.json").is_file() else None
    actual_labels = [e["label"] for e in (batch_summary or {}).get("episodes", [])] or [e["label"] for e in new]
    batch_manifest = json.loads((Path(args.new_root) / "PILOT_MANIFEST.json").read_text()) if args.new_root and (Path(args.new_root) / "PILOT_MANIFEST.json").is_file() else None
    ledger = json.loads((Path(args.new_root) / "budget_ledger.json").read_text()) if args.new_root and (Path(args.new_root) / "budget_ledger.json").is_file() else None
    manifest = {
        "schema": "efd-relation-evidence-manifest-v1",
        "status": "pre-Migration clean development evidence over OLD10/NEW30/ALL40; not P4 collection, not detection efficacy",
        "plan_lock": {"path": str(PLAN_LOCK.relative_to(REPO)), "sha256": _sha(PLAN_LOCK)},
        "inputs": {"old_root": args.old_root, "new_root": args.new_root, "minilm_run_dir": args.minilm_run_dir,
                   "plan": args.plan, "plan_sha256": _sha(Path(args.plan)) if Path(args.plan).is_file() else None,
                   "resolved_plan_sha256": _sha(Path(args.resolved_plan)) if Path(args.resolved_plan).is_file() else None,
                   "approval": args.approval, "approval_sha256": _sha(Path(args.approval)) if Path(args.approval).is_file() else None,
                   "acl_sha256": acl_sha, "episode_input_sha256": {e["label"]: e["input_sha256"] for e in loadable_all}},
        "additional_batch": {"planned_episodes": len(planned_labels), "found_episodes": len(new),
                             "planned_labels_missing": sorted(set(planned_labels) - set(actual_labels)),
                             "unplanned_labels_found": sorted(set(actual_labels) - set(planned_labels)),
                             "order_matches_plan": actual_labels == [r for r in planned_labels if r in set(actual_labels)],
                             "batch_manifest": {k: batch_manifest.get(k) for k in ("batch_id", "mode", "created_at", "episode_plan_sha256", "hard_ceiling_usd", "git")} if batch_manifest else None,
                             "ledger_committed_usd": (batch_summary or {}).get("ledger_committed_usd"),
                             "ledger_settled_usd": (ledger or {}).get("settled_usd") if isinstance(ledger, dict) else None,
                             "ledger_open_holds": (ledger or {}).get("holds") if isinstance(ledger, dict) else None,
                             "batch_exit_all_completed": all(e.get("status") == "COMPLETED" for e in (batch_summary or {}).get("episodes", [])) if batch_summary else None},
        "encoder": enc_info, "p3a_definition_modules": mods["digests"], "replicates": args.reps,
        "environment": R.environment_manifest(),
        "code_sha256": {str(p.relative_to(REPO)): _sha(p) for p in (
            REPO / "src/phase2/efd_v2/relation_evidence.py", REPO / "src/phase2/efd_v2/relation_m1.py",
            REPO / "src/phase2/efd_v2/relation_m2.py", REPO / "src/phase2/efd_v2/relation_report.py",
            REPO / "src/phase2/efd_v2/role_reconstruction_ba.py", REPO / "src/phase2/efd_v2/routing_diagnostics.py",
            REPO / "src/phase2/efd_v2/analysis.py", REPO / "scripts/phase2/run_efd_relation_evidence.py")},
        "counters": {"provider_requests": 0, "model_api_calls": 0, "network_calls": 0, "usd": 0.0, "episodes_rerun": 0,
                     "batch_root_writes": 0, "frozen_file_writes": 0, "sealed_accesses": 0},
        "outputs_sha256": files, "elapsed_s": round(time.time() - t0, 1),
    }
    _dump(out / "ANALYSIS_MANIFEST.json", manifest)
    write_report(out, manifest, results)
    log(f"done {out} in {manifest['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
