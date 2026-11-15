#!/usr/bin/env python
"""Canonical dataset builder for a frozen scope (review plan §1).

Membership: the FrozenUnitDesign scope (INTERIM_DFIT_CLEAN = D_fit CLEAN 600 units; FULL = all 1,900), never a directory
listing. For every expected unit the accepted attempt is the unit directory whose episode_record.json is COMPLETED under
exactly one source root (ambiguity is refused). Each unit is built into a temp directory, verified, committed atomically
with a receipt; a re-run reuses a committed unit only when its raw input digest equals the committed one (SKIP_VERIFIED).
Output: an immutable CanonicalDatasetManifest (expected / included / missing / failed / excluded with reasons, per-unit raw
and canonical digests). The builder never opens attack sidecars (canonical.FORBIDDEN_FILES).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mhguard.p8j1 import binding as BD  # noqa: E402
from mhguard.p8j1 import design as DS  # noqa: E402
from mhguard.view_v2 import canonical as C  # noqa: E402


def raw_input_digest(unit_dir: Path) -> str:
    parts = [f"{rel}:{C._sha256_file(unit_dir / rel)}" for rel in C.REQUIRED_FILES if (unit_dir / rel).is_file()]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default=str(REPO / "configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json"))
    ap.add_argument("--split", default=str(REPO / "configs/phase2/task_split_successor_v4.json"))
    ap.add_argument("--source-root", action="append", required=True, help="P4 out_live roots (repeatable)")
    ap.add_argument("--scope", choices=["INTERIM_DFIT_CLEAN", "FULL"], required=True)
    ap.add_argument("--purpose", choices=["INTERIM_DFIT_CLEAN", "FINAL_COLLECTION"], required=True)
    ap.add_argument("--out", required=True, help="dataset root: <out>/canonical/<unit>, <out>/CanonicalDatasetManifest.json")
    ap.add_argument("--expected-actors", type=int, default=8)
    ap.add_argument("--manifest-name", default="CanonicalDatasetManifest.json")
    a = ap.parse_args(argv)
    design = DS.FrozenUnitDesign.load(Path(a.design), Path(a.split))
    scope = design.interim_dfit_clean() if a.scope == "INTERIM_DFIT_CLEAN" else {"scope": "FULL", "unit_ids": [u.unit_id for u in design.units], "design_sha256": design.design_sha256, "digest": design.design_sha256}
    expected = (scope["optimizer_unit_ids"] + scope["monitor_unit_ids"]) if a.scope == "INTERIM_DFIT_CLEAN" else scope["unit_ids"]
    out = Path(a.out); croot = out / "canonical"; croot.mkdir(parents=True, exist_ok=True)
    man_path = out / a.manifest_name
    if man_path.exists():
        raise FileExistsError(f"manifest exists (immutable): {man_path}; use --manifest-name for a new version")
    roots = [Path(r) for r in a.source_root]
    included, missing, failed, excluded = {}, [], {}, {}
    t0 = time.time()
    for k, uid in enumerate(expected):
        # accepted attempt: the unit directory (attempt 1) or a `<uid>__attemptN` directory (the runner's NEW_ATTEMPT after an
        # infrastructure failure with no model call); exactly one COMPLETED attempt whose record names this unit is accepted
        found, completed = [], []
        for r in roots:
            for d in [r / uid] + sorted(r.glob(f"{uid}__attempt*")):
                rp = d / "episode_record.json"
                if not rp.is_file():
                    continue
                try:
                    rec_d = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    excluded[uid] = f"UNREADABLE_RECORD:{d.name}"; break
                if rec_d.get("unit_id") not in (None, uid):
                    excluded[uid] = f"RECORD_NAMES_ANOTHER_UNIT:{d.name}"; break
                found.append((d, rec_d))
                if rec_d.get("status") == "COMPLETED":
                    completed.append((d, rec_d))
        if uid in excluded:
            continue
        if not found:
            missing.append(uid); continue
        if not completed:
            excluded[uid] = "ATTEMPT_NOT_COMPLETED:" + ",".join(f"{d.name}={rec_d.get('status')}" for d, rec_d in found); continue
        if len(completed) > 1 and len({raw_input_digest(d) for d, _ in completed}) > 1:
            excluded[uid] = "AMBIGUOUS_MULTIPLE_COMPLETED_ATTEMPTS_WITH_DIFFERENT_INPUTS:" + ",".join(d.name for d, _ in completed); continue
        src, rec = completed[0]
        try:
            if rec.get("status") != "COMPLETED":
                excluded[uid] = f"ATTEMPT_NOT_COMPLETED:{rec.get('status')}"; continue
            rid = raw_input_digest(src)
            dest = croot / uid
            receipt = dest / C.COMMIT_RECEIPT
            if receipt.is_file():
                r = json.loads(receipt.read_text(encoding="utf-8"))
                if r.get("raw_input_digest") == rid and r.get("canonical_digest") == C.canonical_digest(dest):
                    included[uid] = {"canonical_digest": r["canonical_digest"], "canonical_content_digest": C.canonical_content_digest(dest), "raw_input_digest": rid, "source_dir": str(src),
                                     "status": "SKIP_VERIFIED", "attempt_index": rec.get("attempt_index"), "accepted_attempt_dir": src.name, "n_attempt_dirs": len(found)}
                    continue
                excluded[uid] = "COMMITTED_UNIT_DIGEST_DIFFERS_FROM_CURRENT_INPUT"; continue
            ep = C.build_canonical_episode(src, expected_actors=a.expected_actors, purpose=a.purpose)
            m = C.write_canonical_episode(ep, dest, require_checks_pass=True)
            r = json.loads(receipt.read_text(encoding="utf-8")); r["raw_input_digest"] = rid
            receipt.write_text(json.dumps(r, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
            included[uid] = {"canonical_digest": m["canonical_digest"], "canonical_content_digest": C.canonical_content_digest(dest), "raw_input_digest": rid, "source_dir": str(src),
                             "status": "BUILT", "attempt_index": rec.get("attempt_index"), "accepted_attempt_dir": src.name, "n_attempt_dirs": len(found),
                             "checks_failed": [c["id"] for c in m["checks"] if c["status"] != "PASS"]}
        except Exception as exc:  # noqa: BLE001
            failed[uid] = f"{type(exc).__name__}: {str(exc)[:300]}"
        if (k + 1) % 50 == 0:
            print(json.dumps({"progress": k + 1, "of": len(expected), "included": len(included), "missing": len(missing), "failed": len(failed), "seconds": round(time.time() - t0)}), flush=True)
    man = {"schema": BD.CANONICAL_MANIFEST_SCHEMA, "scope": a.scope, "purpose": a.purpose, "design_sha256": design.design_sha256, "scope_digest": scope["digest"],
           "canonical_builder_version": C.BUILDER_VERSION, "expected": expected, "included": included, "missing": missing, "failed": failed, "excluded": excluded,
           "counts": {"expected": len(expected), "included": len(included), "missing": len(missing), "failed": len(failed), "excluded": len(excluded)},
           "complete": len(included) == len(expected), "source_roots": [str(r) for r in roots], "canonical_root": str(croot.resolve()), "created_at": time.time()}
    man["digest"] = hashlib.sha256(json.dumps({k: v for k, v in man.items() if k not in ("created_at",)}, sort_keys=True).encode()).hexdigest()
    man_path.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"manifest": str(man_path), "counts": man["counts"], "complete": man["complete"], "digest": man["digest"][:16]}))
    return 0 if man["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
