"""Worker-side verification (review plan §4): ``fit_one`` re-checks the governance identities a production job claims
before training, so a CLI-only check cannot be bypassed by calling the worker directly.

Checked for purpose != ENGINEERING: approval record digest, experiment lock digest, RATIFIED numeric portfolio file
digest (and equality of the job's resolved numeric with that file), feature snapshot digest and the byte identity of
every unit file the job will read, split file digest, and the P8J1 implementation digest. Engineering jobs are only
required to carry an update cap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from . import feature_cache as FC
from . import portfolios as PF
from .cells import build_registry


class WorkerRefusal(PermissionError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_job_spec(spec: Dict[str, Any], repo_root: Path) -> Dict[str, Any]:
    fj = spec["fit_job"]
    gov = spec.get("governance") or {}
    checks: List[Dict[str, Any]] = []

    def add(cid: str, ok: bool, detail: Any = None) -> None:
        checks.append({"id": cid, "status": "PASS" if ok else "FAIL", "detail": detail})

    if fj.get("purpose", "ENGINEERING") == "ENGINEERING" and fj.get("budget_line") in ("ENGINEERING_SMOKE", "ENGINEERING_STUDY", "ENGINEERING_LONG_STUDY", "REFINEMENT_STUDY"):
        cap = {"ENGINEERING_STUDY": 300, "ENGINEERING_LONG_STUDY": 1200, "REFINEMENT_STUDY": 6000}.get(fj.get("budget_line"), 100)   # user-authorised 2026-09-17 / 2026-09-20, never counted
        add("engineering_update_cap", fj.get("max_updates") is not None and fj["max_updates"] <= cap, {"max_updates": fj.get("max_updates"), "cap": cap})
        return _finish(checks, engineering=True)
    # approval
    ap = Path(gov.get("approval_path", ""))
    add("approval_record_present_and_bound", ap.is_file() and _sha(ap) == fj.get("approval_id"), str(ap))
    if ap.is_file():
        a = json.loads(ap.read_text(encoding="utf-8"))
        add("approval_scope_allows_stage", fj.get("stage") in (a.get("allowed_stages") or []) and a.get("status") == "APPROVED", {"stage": fj.get("stage"), "allowed": a.get("allowed_stages")})
    # lock
    lp = Path(gov.get("lock_path", ""))
    add("experiment_lock_present_and_bound", lp.is_file() and _sha(lp) == gov.get("lock_sha256"), str(lp))
    # numeric portfolio file
    npath = Path((fj.get("numeric_source") or {}).get("path", ""))
    if npath.is_file():
        try:
            doc = PF.load(npath)
            v = PF.validate(doc)
            add("numeric_portfolio_ratified_and_bound", v["digest"] == (fj.get("numeric_source") or {}).get("digest") and doc.get("ratified_by") == (fj.get("numeric_source") or {}).get("ratified_by"), v["digest"][:16])
            origin = fj["numeric"].get("origin")
            resolved = PF.resolve(doc, [fj["candidate_id"]] if fj.get("baseline_family") is None else [], n_fit_views=None) if fj.get("baseline_family") is None else None
            if resolved is not None:
                want = resolved["base"] if origin == "BASE" else next((e["numeric"] for e in resolved["by_architecture"][fj["candidate_id"]] if e["portfolio_id"] == origin), None)
                add("job_numeric_equals_ratified_portfolio", want is not None and all(fj["numeric"].get(k) == v for k, v in want.items()), origin)
        except PF.PortfolioError as exc:
            add("numeric_portfolio_ratified_and_bound", False, str(exc))
    else:
        add("numeric_portfolio_ratified_and_bound", False, "numeric_source.path missing")
    # feature snapshot + unit files
    sp = Path(gov.get("snapshot_path", ""))
    if sp.is_file():
        try:
            man = FC.load_snapshot(sp)
            add("feature_snapshot_bound", man["digest"] == (fj.get("data_identity") or {}).get("snapshot_digest"), man["digest"][:16])
            bad = FC.verify_snapshot_files(man, spec["data"]["units"])
            add("unit_files_match_snapshot", not bad, bad or "all units byte-identical")
            allowed = set(man["units"])
            add("job_units_inside_snapshot", set(spec["data"]["units"]) <= allowed, sorted(set(spec["data"]["units"]) - allowed)[:3])
        except Exception as exc:  # noqa: BLE001
            add("feature_snapshot_bound", False, str(exc))
    else:
        add("feature_snapshot_bound", False, "snapshot_path missing")
    # split + code
    split = Path(gov.get("split_path", ""))
    add("split_file_bound", split.is_file() and _sha(split) == (fj.get("data_identity") or {}).get("split_sha256"), str(split))
    impl = sorted((repo_root / "src" / "mhguard" / "p8j1").glob("*.py"))
    tests = sorted((repo_root / "tests" / "p5p7").glob("test_p8j1_*.py"))
    reg = build_registry(impl, tests)
    add("implementation_digest_bound", reg["implementation_digest"] == fj.get("code_digest"), reg["implementation_digest"][:16])
    add("data_admission_lists_present", bool(spec["data"].get("optimizer_units")) and spec["data"].get("monitor_units") is not None)
    return _finish(checks, engineering=False)


def _finish(checks: List[Dict[str, Any]], engineering: bool) -> Dict[str, Any]:
    failed = [c["id"] for c in checks if c["status"] == "FAIL"]
    out = {"schema": "mhguard-p8j1-worker-verification-v1", "engineering": engineering, "checks": checks, "status": "PASS" if not failed else "FAIL", "failed": failed}
    if failed:
        raise WorkerRefusal(f"worker verification failed: {failed}")
    return out
