"""Shared helpers for the P8 chain drivers (subprocess steps with a JSON log, fail-fast, resumable by output existence)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
ENV_BASE = {"PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": str(REPO / "src")}


class ChainStop(RuntimeError):
    pass


class Chain:
    def __init__(self, log_path: Path, threads: int = 2):
        self.log_path = Path(log_path); self.steps: List[Dict] = []
        self.env = dict(os.environ, **ENV_BASE, OMP_NUM_THREADS=str(threads))
        if self.log_path.is_file():
            self.steps = json.loads(self.log_path.read_text()).get("steps", [])

    def _save(self, status: str = "RUNNING") -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(json.dumps({"schema": "mhguard-p8-chain-log-v1", "status": status, "steps": self.steps, "updated_at": time.time()}, indent=1))

    def run(self, name: str, cmd: Sequence[str], *, done_if: Optional[Path] = None, cwd: Path = REPO, expect_json: bool = True) -> Optional[dict]:
        """Run one step; skip when ``done_if`` exists (resume). The last stdout line is parsed as JSON when expected."""
        if done_if is not None and Path(done_if).exists():
            self.steps.append({"step": name, "status": "SKIPPED_OUTPUT_EXISTS", "output": str(done_if)}); self._save()
            print(json.dumps({"step": name, "status": "SKIPPED_OUTPUT_EXISTS"}), flush=True)
            return None
        t0 = time.time()
        print(json.dumps({"step": name, "cmd": " ".join(str(c) for c in cmd)[:400]}), flush=True)
        p = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=self.env, capture_output=True, text=True)
        tail = (p.stdout.strip().splitlines() or [""])[-1]
        parsed = None
        if expect_json and tail.startswith("{"):
            try:
                parsed = json.loads(tail)
            except json.JSONDecodeError:
                parsed = None
        rec = {"step": name, "returncode": p.returncode, "seconds": round(time.time() - t0, 1), "stdout_tail": tail[:2000], "stderr_tail": p.stderr[-2000:], "result": parsed}
        self.steps.append(rec); self._save()
        print(json.dumps({"step": name, "rc": p.returncode, "seconds": rec["seconds"], "result": parsed if parsed is not None else tail[:300]}), flush=True)
        if p.returncode != 0:
            self._save("STOPPED")
            raise ChainStop(f"{name} failed (rc {p.returncode}): {(p.stderr.strip().splitlines() or [tail])[-1][:500]}")
        return parsed

    def finish(self, status: str, gate: Optional[str] = None) -> None:
        self.steps.append({"step": "END", "status": status, "gate": gate}); self._save(status)
        print(json.dumps({"status": status, "gate": gate}), flush=True)


def test_summary(chain: Chain, out_dir: Path, name: str = "test_summary.json") -> Path:
    """Run the readiness suite with a junit report and write {passed, failed, tests} for the validators."""
    junit = out_dir / "junit.xml"
    chain.run("readiness_tests", [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/p5p7", f"--junitxml={junit}"], expect_json=False)
    root = ET.parse(junit).getroot(); cases = list(root.iter("testcase"))
    failed = [c for c in cases if c.find("failure") is not None or c.find("error") is not None]
    summ = {"passed": len(cases) - len(failed), "failed": len(failed), "tests": [c.get("name") for c in cases], "source": str(junit), "created_at": time.time()}
    (out_dir / name).write_text(json.dumps(summ, indent=1))
    if failed:
        raise ChainStop(f"{len(failed)} readiness test(s) failed: {[c.get('name') for c in failed][:5]}")
    return out_dir / name


P4_ROOTS = [REPO / "results/phase2/p4_collection_v1/parallel_plan_20260911" / f"stream{i}_{k}_shard{j}" / "out_live"
            for i, k, j in ((1, "CLEAN", 0), (2, "CLEAN", 1), (3, "CLEAN", 2), (4, "ATTACK", 0), (5, "ATTACK", 1), (6, "ATTACK", 2))]
