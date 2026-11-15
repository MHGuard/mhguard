"""CLI: run one P8J1 fit job from a JSON job file (used by the queue). The worker verifies the job's governance
identities itself (review plan §4) and refuses before training when they do not hold.

Job JSON: {"fit_job": {...FitJob fields...}, "data": {"feature_cache_dir", "units", "task_of_unit", "optimizer_units"?, "monitor_units"?},
           "governance": {"approval_path", "lock_path", "lock_sha256", "snapshot_path", "split_path"}?, "out_dir": ...}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from mhguard.p8j1.driver import FitData, FitJob, NumericConfig, run_with_retry  # noqa: E402
from mhguard.p8j1.feature_cache import load_unit_views  # noqa: E402
from mhguard.p8j1.worker_guard import WorkerRefusal, verify_job_spec  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.job).read_text(encoding="utf-8"))
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        ver = verify_job_spec(spec, REPO)
    except WorkerRefusal as exc:
        (out_dir / "REFUSAL.json").write_text(json.dumps({"kind": "WORKER_VERIFICATION_FAILED", "error": str(exc), "at": time.time()}, indent=1))
        print(json.dumps({"fit_id": spec["fit_job"]["fit_id"], "status": "REFUSED", "error": str(exc)}))
        return 2
    (out_dir / "WORKER_VERIFICATION.json").write_text(json.dumps(ver, indent=1, default=str))
    fj = dict(spec["fit_job"])
    fj["numeric"] = NumericConfig(**fj["numeric"])
    job = FitJob(**fj)
    cache = Path(spec["data"]["feature_cache_dir"])
    views = {u: load_unit_views(cache / f"{u}.pt") for u in spec["data"]["units"]}
    task_of = {u: int(t) for u, t in spec["data"]["task_of_unit"].items() if u in views}
    if job.baseline_family == "NATIVE_G_SAFEGUARD":                      # supervised path: typed labels, own driver (gs_fit)
        from mhguard.p8j1.gs_fit import GSJob, gs_fit
        from mhguard.p8j1.labels import LabelDataset
        labels = LabelDataset.from_json(Path(spec["data"]["label_dataset_path"]))
        fp, n = job.family_params, job.numeric
        gjob = GSJob(fit_id=job.fit_id, replicate_id=job.replicate_id, config_id=n.origin, lr=n.lr, weight_decay=n.weight_decay, dropout=float(fp["dropout"]),
                     hidden=int(fp["hidden"]), heads=int(fp["heads"]), layers=int(fp["layers"]), patience=n.patience, epochs_max=n.epochs_max, batch_units=n.batch,
                     seeds=dict(job.seeds), fit_tasks=list(job.fit_tasks), monitor_tasks=list(job.monitor_tasks), device=job.device, budget_line=job.budget_line,
                     purpose=job.purpose, max_updates=job.max_updates, parent_experiment_id=job.parent_experiment_id,
                     label_dataset_digest=(job.data_identity.get("label_dataset_digest") or ("ENGINEERING" if job.purpose == "ENGINEERING" else "UNBOUND")),
                     grad_clip_norm=n.grad_clip_norm, min_improvement_rel=n.min_improvement_rel,
                     **({"supervised_family": spec["data"]["g_supervised_family"]} if spec["data"].get("g_supervised_family") else {}))
        allowed = list(spec["data"].get("optimizer_units") or views) + list(spec["data"].get("monitor_units") or [])
        rec = gs_fit(gjob, views, labels, allowed, task_of, out_dir, monitor_units=spec["data"].get("g_monitor_units"))
        print(json.dumps({"fit_id": job.fit_id, "status": rec["status_and_attempts"]["status"], "family": "NATIVE_G_SAFEGUARD"}))
        return 0 if rec["status_and_attempts"]["status"] == "COMPLETED" else 1
    data = FitData(views, task_of, optimizer_units=spec["data"].get("optimizer_units"), monitor_units=spec["data"].get("monitor_units"))
    rec = run_with_retry(job, data, out_dir)
    print(json.dumps({"fit_id": job.fit_id, "status": rec["status_and_attempts"]["status"]}))
    return 0 if rec["status_and_attempts"]["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
