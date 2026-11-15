"""Scoped ValidationReport and ExecutionApproval (review plan §0/§3/§4).

Scopes: INTERIM_DFIT_CLEAN (MH P8.1 core + clean-only comparators may train; no D_dev evaluation), FULL_SEARCH (D_dev
evaluation, supervised G, P8.2–P8.5), CALIBRATION_AND_PACKAGE (P8.6 + package). Each check yields PASS / FAIL /
NOT_APPLICABLE / BLOCKED plus the sha256 of the evidence it looked at. A scope is PASS only when every applicable check
passes; unavailable comparators block their own family, never the MH core. The worker re-reads the approval before any
production fit (worker_guard).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

SCOPES = ("INTERIM_DFIT_CLEAN", "FULL_SEARCH", "CALIBRATION_AND_PACKAGE")
STAGES_BY_SCOPE = {"INTERIM_DFIT_CLEAN": ("MEASUREMENT", "P8_1_CORE", "BASELINE_CLEAN_SEARCH"),
                   "FULL_SEARCH": ("P8_1_EVALUATE", "P8_2_NUMERIC", "P8_3_SEED", "P8_5_SELECT", "ABLATION", "BASELINE", "GS_SUPERVISED"),   # P8_4_REFIT superseded 2026-09-14
                   "CALIBRATION_AND_PACKAGE": ("P8_6_CALIBRATION", "PACKAGE")}
CHECKS = {
    "INTERIM_DFIT_CLEAN": ["expected_set_equality", "source_raw_preservation", "canonical_checks_pass", "role_source_arc_invariants", "fixed_monitor_set",
                           "dependency_closure", "readiness_tests_pass", "approved_numeric_config", "phase_scope_finalized", "cache_mismatch_rejection",
                           "job_resume_identity_rejection", "finite_losses_gradients", "encoder_offline_policy", "feature_snapshot_verified",
                           "labels_absent_from_feature_identity", "native_baseline_binding"],
    "FULL_SEARCH": ["interim_subset_equality", "label_dataset_bound", "ddev_four_family_completeness", "metric_selector_regression", "flow_reference_policy",
                    "comparator_row_policy", "g_supervised_admission"],
    "CALIBRATION_AND_PACKAGE": ["frozen_configuration", "dcal_access_approval", "package_roundtrip"],
}
TEST_EVIDENCE = {"cache_mismatch_rejection": "test_feature_cache_refuses_identity_drift", "job_resume_identity_rejection": "test_driver_bounded_fit_record_resume_and_cap",
                 "finite_losses_gradients": "test_driver_bounded_fit_record_resume_and_cap", "metric_selector_regression": "test_selector_rules",
                 "package_roundtrip": "test_package_strictness_and_fresh_process_roundtrip", "g_supervised_admission": "test_gs_admission_and_truth_free_score_path",
                 "role_source_arc_invariants": "test_canonical_v2", "comparator_row_policy": "test_bg_per_checkpoint_adapter_carries_silent_actors",
                 "flow_reference_policy": "test_orchestrate_round_trip_engineering"}


def _sha(obj: Any) -> str:
    if isinstance(obj, Path):
        return hashlib.sha256(obj.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def run_validation(scope: str, evidence: Dict[str, Any], out_path: Optional[Path] = None) -> Dict[str, Any]:
    """``evidence`` carries, per check id, the object the check inspects (a dict/path) plus, where the check is a computed
    predicate, the boolean result under ``<id>__ok``. Unknown scope or missing evidence -> BLOCKED for that check."""
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope}")
    checks: List[Dict[str, Any]] = []
    for cid in CHECKS[scope]:
        ev = evidence.get(cid)
        ok = evidence.get(cid + "__ok")
        na = evidence.get(cid + "__not_applicable", False)
        if na:
            status = "NOT_APPLICABLE"
        elif ev is None and ok is None:
            status = "BLOCKED"
        elif ok is None:
            status = "PASS" if bool(ev) else "FAIL"
        else:
            status = "PASS" if bool(ok) else "FAIL"
        checks.append({"id": cid, "status": status, "evidence_sha256": (_sha(ev) if ev is not None else None),
                       "test": TEST_EVIDENCE.get(cid), "detail": evidence.get(cid + "__detail")})
    applicable = [c for c in checks if c["status"] != "NOT_APPLICABLE"]
    status = "PASS" if all(c["status"] == "PASS" for c in applicable) else ("BLOCKED" if any(c["status"] == "BLOCKED" for c in applicable) else "FAIL")
    rep = {"schema": "mhguard-p8-scoped-validation-report-v1", "scope": scope, "status": status, "checks": checks, "allowed_stages_if_pass": list(STAGES_BY_SCOPE[scope]),
           "created_at": time.time()}
    rep["digest"] = _sha({k: v for k, v in rep.items() if k != "created_at"})
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep


def write_approval(out_path: Path, *, scope: str, validation_report: Dict[str, Any], approved_by: str, approved_on: str, caps: Dict[str, Any],
                   lock_sha256: Optional[str], allowed_stages: Optional[Sequence[str]] = None, note: Optional[str] = None) -> Dict[str, Any]:
    if validation_report.get("status") != "PASS" or validation_report.get("scope") != scope:
        raise PermissionError("an ExecutionApproval requires a PASS validation report of the same scope")
    rec = {"schema": "mhguard-p8-execution-approval-v1", "status": "APPROVED", "scope": scope, "allowed_stages": list(allowed_stages or STAGES_BY_SCOPE[scope]),
           "approved_by": approved_by, "approved_on": approved_on, "validation_report_digest": validation_report["digest"], "lock_sha256": lock_sha256,
           "caps": dict(caps), "note": note, "created_at": time.time()}
    rec["digest"] = _sha({k: v for k, v in rec.items() if k != "created_at"})
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"approval exists: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return rec


def check_approval(approval_path: Path, *, stage: str, validation_digest: Optional[str] = None) -> Dict[str, Any]:
    a = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    if a.get("status") != "APPROVED":
        raise PermissionError("approval status is not APPROVED")
    if _sha({k: v for k, v in a.items() if k not in ("digest", "created_at")}) != a.get("digest"):
        raise PermissionError("approval digest mismatch")
    if stage not in a.get("allowed_stages", []):
        raise PermissionError(f"stage {stage} is not covered by the approval ({a.get('allowed_stages')})")
    if validation_digest is not None and a.get("validation_report_digest") != validation_digest:
        raise PermissionError("approval was issued for a different validation report")
    return a
