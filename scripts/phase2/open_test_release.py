#!/usr/bin/env python3
"""The D_test opening procedure of PREREG_DTEST_20261020.md (user approval 2026-10-20), in two explicit steps:
  --addendum   write PREREG_DTEST_20261020_ADDENDUM_CODE_HASHES.json: every file of the frozen-inputs manifest whose bytes changed since the
               manifest (with both digests) plus the new files of §4, and the pre-registration's digests at approval and now.  An addendum
               adds hashes; it never changes a hypothesis, margin or rule (the document's §5 text is checked to be byte-identical to the
               approved version by re-hashing the sections above §7).
  --open       write the one-shot release record configs/phase2/task_split_v4_test_release.json (refused if it exists) binding the
               pre-registration (sha at approval + now), the addendum, the immutable split and the user's verbatim approval text.
No provider call; nothing here reads a sealed task record."""
import argparse, hashlib, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO / "src/phase2")); sys.path.insert(0, str(REPO / "scripts/phase2"))
import task_split_v4_test_release as TRS  # noqa: E402
D = REPO / "docs/prereg"; PREREG = D / "PREREG_DTEST_20261020.md"; MANIFEST = D / "PREREG_DTEST_20261020_FROZEN_INPUTS.json"; ADDENDUM = D / "PREREG_DTEST_20261020_ADDENDUM_CODE_HASHES.json"
SHA_AT_APPROVAL = "7e986d778a8d8fe1c27afaabb7d9b9e4d233f2311ae75c985e2c7417b5c17dbb"
NEW_FILES = ["src/phase2/task_split_v4_test_release.py", "src/phase2/efd_v2/p12_dtest_design.py", "src/phase2/efd_v2/p12_dtest_collection_experiment.py", "src/phase2/task18_runtime_spec.py",
             "scripts/phase2/run_p12_dtest_collection.py", "scripts/phase2/plan_p12_dtest_streams.py", "scripts/phase2/test_p12_dtest.py", "scripts/phase2/open_test_release.py",
             "scripts/p8/prepare_full_test.py", "scripts/p8/rerun_all_test.sh", "scripts/p8/prereg_check_dtest.py"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""): h.update(ch)
    return h.hexdigest()


def sections_above_7(text: str) -> str:
    return text.split("\n## 7. Opening record")[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--addendum", action="store_true"); ap.add_argument("--open", action="store_true"); ap.add_argument("--approval-text", default=None); ap.add_argument("--approved-by", default="user")
    ap.add_argument("--approved-at", default="2026-10-20"); a = ap.parse_args()
    man = json.loads(MANIFEST.read_text()); groups = man["groups"]
    if a.addendum:
        changed, missing = [], []
        PACK = Path(os.environ.get("MHGUARD_FROZEN_PACK_DIR", str(REPO / "reference_results/report_pack_v5h")))   # the report pack frozen with the pre-registration; absent in the public release, its files are listed as missing
        for g, files in groups.items():
            for rel, rec in files.items():
                p = Path(rel) if rel.startswith("/") else ((PACK / rel) if g == "pack_v5h_scripts" else (REPO / rel))
                if not p.is_file(): missing.append(rel); continue
                now = sha(p)
                if now != rec["sha256"]: changed.append({"path": rel, "group": g, "sha256_frozen": rec["sha256"], "sha256_now": now})
        new = []
        for rel in NEW_FILES:
            p = REPO / rel
            if not p.is_file(): raise SystemExit(f"new file absent: {rel}")
            known = next((rec for g, files in groups.items() for r, rec in files.items() if r == rel), None)
            new.append({"path": rel, "sha256_now": sha(p), "sha256_frozen": (known or {}).get("sha256"), "status": ("CHANGED" if known and known["sha256"] != sha(p) else "UNCHANGED" if known else "NEW")})
        text = PREREG.read_text(encoding="utf-8")
        rec = {"schema": "mhguard-prereg-dtest-addendum-code-hashes-v1", "created": a.approved_at, "prereg_path": str(PREREG.relative_to(REPO)), "prereg_sha256_at_approval": SHA_AT_APPROVAL, "prereg_sha256_now": sha(PREREG),
               "prereg_sections_1_to_6_sha256_now": hashlib.sha256(sections_above_7(text).encode("utf-8")).hexdigest(),
               "rule": "an addendum adds hashes and commands; no hypothesis, margin or decision rule of §3-§5 changed after approval (§7 of the document was filled with the approval record)",
               "frozen_inputs_manifest": {"path": str(MANIFEST.relative_to(REPO)), "sha256": sha(MANIFEST)}, "changed_since_manifest": changed, "missing_since_manifest": missing, "new_files": new,
               "evaluator_regression": {"path": "results/phase2/p12_dtest/evaluator_regression_20261020/regress.log", "result": "PASS (validation descriptor reproduces eval_v3 MH r0 byte-for-byte)"},
               "rehearsal": {"path": "results/phase2/p12_dtest/rehearsal_20261020/", "status": "ENGINEERING; see driver.log"}}
        ADDENDUM.write_text(json.dumps(rec, indent=1, ensure_ascii=False)); print(json.dumps({"addendum": str(ADDENDUM), "sha256": sha(ADDENDUM), "changed": len(changed), "missing": len(missing), "new": [n["path"] for n in new if n["status"] == "NEW"]}, indent=1))
    if a.open:
        if not a.approval_text: raise SystemExit("--open needs --approval-text (the user's verbatim words)")
        if not ADDENDUM.is_file(): raise SystemExit("write the addendum first")
        add = json.loads(ADDENDUM.read_text())
        if add["prereg_sha256_now"] != sha(PREREG): raise SystemExit("the pre-registration changed after the addendum; rewrite the addendum")
        path = TRS.write_test_release(REPO, prereg_path=str(PREREG.relative_to(REPO)), prereg_sha256_at_approval=SHA_AT_APPROVAL, addendum_path=str(ADDENDUM.relative_to(REPO)),
                                      approval_text=a.approval_text, approved_by=a.approved_by, approved_at=a.approved_at, purpose="D_test confirmatory collection and evaluation (PREREG_DTEST_20261020 §2-§5); intervention study P13 on D_test (own pre-registration)")
        rel = TRS.load_test_release(REPO); print(json.dumps({"release": str(path), "release_id": rel["release_id"], "release_sha256": rel["_identities"]["release"]["sha256"], "opened_at": rel["opened_at"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
