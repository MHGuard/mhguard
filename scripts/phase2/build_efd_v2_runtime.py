#!/usr/bin/env python3
"""Build .research/local/marble_runtime_efd_v2 (the EFD V2 runtime: communication package, engine/agent/graph/planner/config/prompting edits)
from the patched compat runtime .research/local/marble_runtime by applying patches/marble_runtime/10_efd_v2_runtime_delta.patch.
Fail-closed: the base code digest and the result code digest must equal the values recorded in patches/marble_runtime/PATCH_SERIES.json.
The base is copied (``*.py``, data files and compose files; ``__pycache__`` excluded); the base tree is never written."""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
BASE = REPO / ".research/local/marble_runtime"; TARGET = REPO / ".research/local/marble_runtime_efd_v2"
PATCH = REPO / "patches/marble_runtime/10_efd_v2_runtime_delta.patch"; REC = json.loads((REPO / "patches/marble_runtime/PATCH_SERIES.json").read_text())["10_efd_v2_runtime_delta.patch"]
def code_sha(root):
    d = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*.py"))}; return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
def main():
    if not (BASE / "marble").is_dir(): raise SystemExit("base runtime missing: run scripts/phase2/build_marble_runtime.py first")
    if code_sha(BASE / "marble") != REC["base_code_sha256"]: raise SystemExit("base runtime code digest differs from the recorded value")
    if TARGET.exists(): raise SystemExit(f"target exists: {TARGET} (remove it yourself to rebuild)")
    tmp = TARGET.with_name(TARGET.name + ".building"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    shutil.copytree(BASE / "marble", tmp / "marble", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "dbdata", "logs"))
    shutil.copy2(BASE / "pyproject.toml", tmp / "pyproject.toml")
    r = subprocess.run(["patch", "-p1", "--forward", "--no-backup-if-mismatch", "-i", str(PATCH)], cwd=str(tmp), capture_output=True, text=True)
    if r.returncode != 0: raise SystemExit("patch failed:\n" + r.stdout + r.stderr)
    got = code_sha(tmp / "marble")
    if got != REC["post_code_sha256"]: raise SystemExit(f"result code digest {got[:16]} != recorded {REC['post_code_sha256'][:16]}")
    tmp.rename(TARGET); print(json.dumps({"target": str(TARGET), "code_sha256": got, "files_patched": REC["n_files"]}, indent=1))
if __name__ == "__main__": main()
