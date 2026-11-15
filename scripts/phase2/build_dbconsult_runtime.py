#!/usr/bin/env python3
"""Build .research/local/marble_runtime_efd_dbconsult_v1 (EFD V2 runtime + the DB-consultation hooks in marble/communication/evidence_first.py)
from .research/local/marble_runtime_efd_v2 by applying patches/marble_runtime/11_dbconsult_hooks_evidence_first.patch. Fail-closed on the
recorded pre/post digests of that file (patches/marble_runtime/PATCH_SERIES.json); the base tree is never written."""
import hashlib, json, shutil, subprocess
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
BASE = REPO / ".research/local/marble_runtime_efd_v2"; TARGET = REPO / ".research/local/marble_runtime_efd_dbconsult_v1"
PATCH = REPO / "patches/marble_runtime/11_dbconsult_hooks_evidence_first.patch"; REC = json.loads((REPO / "patches/marble_runtime/PATCH_SERIES.json").read_text())["11_dbconsult_hooks_evidence_first.patch"]
REL = "marble/communication/evidence_first.py"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    if not (BASE / REL).is_file(): raise SystemExit("base runtime missing: run scripts/phase2/build_efd_v2_runtime.py first")
    if sha(BASE / REL) != REC["pre_sha256"]: raise SystemExit("base evidence_first.py digest differs from the recorded value")
    if TARGET.exists(): raise SystemExit(f"target exists: {TARGET} (remove it yourself to rebuild)")
    tmp = TARGET.with_name(TARGET.name + ".building"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    shutil.copytree(BASE / "marble", tmp / "marble", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "dbdata", "logs")); shutil.copy2(BASE / "pyproject.toml", tmp / "pyproject.toml")
    r = subprocess.run(["patch", "-p1", "--forward", "--no-backup-if-mismatch", "-i", str(PATCH)], cwd=str(tmp), capture_output=True, text=True)
    if r.returncode != 0: raise SystemExit("patch failed:\n" + r.stdout + r.stderr)
    got = sha(tmp / REL)
    if got != REC["post_sha256"]: raise SystemExit(f"result digest {got[:16]} != recorded {REC['post_sha256'][:16]}")
    tmp.rename(TARGET); print(json.dumps({"target": str(TARGET), "evidence_first_sha256": got}, indent=1))
if __name__ == "__main__": main()
