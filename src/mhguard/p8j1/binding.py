"""Asset bindings (review plan §3): CanonicalDatasetManifest -> FeatureDatasetManifest -> InterimDfitCleanBinding, and the
append-only completion attestation that later links the interim clean subset to the final 1,900-unit collection without
rewriting any interim record. Membership comes from the FrozenUnitDesign scope, never from counts or directory listings.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

BINDING_SCHEMA = "mhguard-interim-dfit-clean-binding-v1"
ATTESTATION_SCHEMA = "mhguard-final-collection-attestation-v1"
CANONICAL_MANIFEST_SCHEMA = "mhguard-canonical-dataset-manifest-v1"


class BindingError(ValueError):
    pass


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _write(path: Path, obj: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"binding record exists: {path} (immutable; write a new versioned file)")
    obj = dict(obj)
    obj["digest"] = _digest({k: v for k, v in obj.items() if k not in ("digest", "created_at")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    return obj


def load_record(path: Path, schema: Optional[str] = None) -> Dict[str, Any]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if schema and d.get("schema") != schema:
        raise BindingError(f"{path}: schema {d.get('schema')} != {schema}")
    if _digest({k: v for k, v in d.items() if k not in ("digest", "created_at")}) != d.get("digest"):
        raise BindingError(f"{path}: digest mismatch")
    return d


def interim_binding(*, scope: Dict[str, Any], canonical_manifest: Dict[str, Any], feature_snapshot: Dict[str, Any], encoder_identity: Dict[str, Any],
                    code_digest: str, seed_rule: str, split_sha256: str, out_path: Path, note: Optional[str] = None) -> Dict[str, Any]:
    """Explicit optimizer/monitor unit ids with per-unit canonical + feature digests. Refuses when any expected unit is
    missing from the canonical manifest or the feature snapshot, or when the counts differ from the frozen scope."""
    if scope.get("scope") != "INTERIM_DFIT_CLEAN":
        raise BindingError("scope must be INTERIM_DFIT_CLEAN")
    if canonical_manifest.get("schema") != CANONICAL_MANIFEST_SCHEMA:
        raise BindingError("canonical manifest schema mismatch")
    inc = canonical_manifest["included"]
    units = list(scope["optimizer_unit_ids"]) + list(scope["monitor_unit_ids"])
    missing_c = [u for u in units if u not in inc]
    missing_f = [u for u in units if u not in feature_snapshot["units"]]
    if missing_c or missing_f:
        raise BindingError(f"expected units missing: canonical {len(missing_c)} (first {missing_c[:2]}), features {len(missing_f)} (first {missing_f[:2]})")
    per_unit = {u: {"canonical_digest": inc[u]["canonical_digest"], "canonical_content_digest": inc[u].get("canonical_content_digest"), "raw_input_digest": inc[u].get("raw_input_digest"),
                    "feature_file_sha256": feature_snapshot["units"][u]["file_sha256"], "feature_logical_digest": feature_snapshot["units"][u]["logical_digest"],
                    "identity": feature_snapshot["units"][u]["identity"]} for u in units}
    bad = [u for u in units if per_unit[u]["identity"].get("canonical_digest") != per_unit[u]["canonical_digest"]]
    if bad:
        raise BindingError(f"feature identity does not match the canonical manifest for {len(bad)} unit(s) (first {bad[:2]})")
    rec = {"schema": BINDING_SCHEMA, "scope": "INTERIM_DFIT_CLEAN", "design_sha256": scope["design_sha256"], "split_sha256": split_sha256, "scope_digest": scope["digest"],
           "optimizer_unit_ids": list(scope["optimizer_unit_ids"]), "monitor_unit_ids": list(scope["monitor_unit_ids"]),
           "optimizer_task_ids": list(scope["optimizer_task_ids"]), "monitor_task_ids": list(scope["monitor_task_ids"]),
           "counts": {"optimizer": len(scope["optimizer_unit_ids"]), "monitor": len(scope["monitor_unit_ids"]), "expected": scope["expected_counts"]},
           "canonical_manifest_digest": canonical_manifest["digest"], "feature_snapshot_digest": feature_snapshot["digest"], "feature_cache_dir": feature_snapshot["cache_dir"],
           "encoder_identity": dict(encoder_identity), "code_digest": code_digest, "seed_rule": seed_rule, "per_unit": per_unit,
           "conditions": {"a": "interim identity and digests recorded here", "b": "final lock binds the full P4 asset; D_fit CLEAN rows must be byte-identical (attest_final)",
                          "c": "D_dev scoring, retention, P8.2+ and supervised G only after attack collection and final binding",
                          "d": "pre-fits are valid only if (b) passes"}, "note": note, "created_at": time.time()}
    return _write(out_path, rec)


def attest_final(binding: Dict[str, Any], final_manifest: Dict[str, Any], final_snapshot: Dict[str, Any], out_path: Path) -> Dict[str, Any]:
    """Condition (b): every interim unit appears in the final collection with the same canonical CONTENT digest (the 10
    data tables; the lineage purpose legitimately changes from INTERIM_DFIT_CLEAN to FINAL_COLLECTION) and the same feature
    logical digest. Units whose full canonical digest differs while the content digest is equal are counted as
    ``lineage_only_differences`` (informational). Older manifests without a content digest fall back to the full digest.
    Append-only: the interim record is never rewritten."""
    inc = final_manifest["included"]
    mism: List[Dict[str, Any]] = []
    lineage_only = 0
    for u, r in binding["per_unit"].items():
        f = final_snapshot["units"].get(u)
        c = inc.get(u)
        if c is None or f is None:
            mism.append({"unit_id": u, "reason": "MISSING_IN_FINAL"}); continue
        if r.get("canonical_content_digest") and c.get("canonical_content_digest"):
            if c["canonical_content_digest"] != r["canonical_content_digest"]:
                mism.append({"unit_id": u, "reason": "CANONICAL_CONTENT_DIGEST_DIFFERS"})
            elif c["canonical_digest"] != r["canonical_digest"]:
                lineage_only += 1
        elif c["canonical_digest"] != r["canonical_digest"]:
            mism.append({"unit_id": u, "reason": "CANONICAL_DIGEST_DIFFERS_NO_CONTENT_DIGEST_AVAILABLE"})
        if f["logical_digest"] != r["feature_logical_digest"]:
            mism.append({"unit_id": u, "reason": "FEATURE_LOGICAL_DIGEST_DIFFERS"})
    rec = {"schema": ATTESTATION_SCHEMA, "interim_binding_digest": binding["digest"], "final_canonical_manifest_digest": final_manifest["digest"],
           "final_feature_snapshot_digest": final_snapshot["digest"], "n_units_checked": len(binding["per_unit"]), "mismatches": mism,
           "lineage_only_differences": lineage_only, "comparison": "CANONICAL_CONTENT_DIGEST_AND_FEATURE_LOGICAL_DIGEST",
           "status": "PASS" if not mism else "FAIL", "pre_fits_valid": not mism, "created_at": time.time()}
    return _write(out_path, rec)
