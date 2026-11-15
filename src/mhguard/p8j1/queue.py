"""Fit queue with reservations, a durable quota ledger, worker leases and heartbeats (review A6).

* One process per fit, at most ``concurrency`` (>= 1) at a time; the GPU concurrency starts at 1 in production and is
  changed only by the user after the 12-anchor measurement.
* A fit directory is reserved with an exclusive lock file before its process starts; a fresh lock held by another
  worker means LEASED_ELSEWHERE; a stale lock (no heartbeat within the lease timeout) is reclaimed and recorded.
* The quota ledger reserves a slot per budget line BEFORE starting (MH_SEARCH 432, MATCHED_ABLATION 40,
  NEURAL_BASELINE 85 = 557; 5 of the 562 stay an unassigned reserve that nothing may draw automatically); engineering
  smoke and measurement runs are counted separately and never against the quota. Attempts per fit are capped durably.
"""
from __future__ import annotations

import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

QUOTA_CAPS = {"MH_SEARCH": 432, "MATCHED_ABLATION": 40, "NEURAL_BASELINE": 85}
RESERVE_UNASSIGNED = 5
TOTAL_NEURAL_FIT_MAXIMUM = sum(QUOTA_CAPS.values()) + RESERVE_UNASSIGNED   # 562
NON_QUOTA_LINES = ("ENGINEERING_SMOKE", "ENGINEERING_STUDY", "ENGINEERING_LONG_STUDY", "REFINEMENT_STUDY", "MEASUREMENT")
LEASE_TIMEOUT_SECONDS = 1800.0
MAX_ATTEMPTS_PER_FIT = 2
LOCK_FILE = "RESERVATION.lock"


class QuotaExceeded(RuntimeError):
    pass


class LeasedElsewhere(RuntimeError):
    pass


class QuotaLedger:
    """JSON ledger guarded by an fcntl lock; every mutation is read-modify-write under the lock."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.is_file():
            self._write({"schema": "mhguard-p8-quota-ledger-v1", "caps": dict(QUOTA_CAPS), "reserve_unassigned": RESERVE_UNASSIGNED,
                         "total_neural_fit_maximum": TOTAL_NEURAL_FIT_MAXIMUM, "reserved": {}, "completed": {}, "released": {}, "attempts": {}, "non_quota": {}})

    def _write(self, d: Dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def _locked(self):
        lock = open(self.path.with_suffix(".lock"), "a+")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return lock

    def _mutate(self, fn):
        lock = self._locked()
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            out = fn(d)
            self._write(d)
            return out
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    @staticmethod
    def _used(d: Dict, line: str) -> int:
        return sum(1 for v in d["reserved"].values() if v == line) + sum(1 for v in d["completed"].values() if v == line)

    def reserve(self, fit_id: str, budget_line: str) -> Dict:
        def fn(d):
            att = d["attempts"].get(fit_id, 0)
            if att >= MAX_ATTEMPTS_PER_FIT:
                raise QuotaExceeded(f"{fit_id}: attempt cap {MAX_ATTEMPTS_PER_FIT} reached")
            if fit_id in d["completed"]:
                return {"status": "ALREADY_COMPLETED"}
            if budget_line in NON_QUOTA_LINES:
                d["non_quota"][fit_id] = budget_line
            else:
                if budget_line not in d["caps"]:
                    raise QuotaExceeded(f"{fit_id}: budget line {budget_line!r} has no cap (the 5 unassigned reserve is not a line)")
                if fit_id not in d["reserved"] and self._used(d, budget_line) >= d["caps"][budget_line]:
                    raise QuotaExceeded(f"{budget_line}: cap {d['caps'][budget_line]} reached")
                d["reserved"][fit_id] = budget_line
            d["attempts"][fit_id] = att + 1
            return {"status": "RESERVED", "attempt": att + 1, "used": None if budget_line in NON_QUOTA_LINES else self._used(d, budget_line)}
        return self._mutate(fn)

    def complete(self, fit_id: str, ok: bool) -> None:
        def fn(d):
            line = d["reserved"].pop(fit_id, None)
            if line is None:
                return
            (d["completed"] if ok else d["released"])[fit_id] = line
        self._mutate(fn)

    def summary(self) -> Dict:
        d = json.loads(self.path.read_text(encoding="utf-8"))
        return {"used_by_line": {k: self._used(d, k) for k in d["caps"]}, "caps": d["caps"], "reserve_unassigned": d["reserve_unassigned"],
                "n_completed": len(d["completed"]), "n_reserved": len(d["reserved"]), "n_non_quota": len(d["non_quota"])}


def _heartbeat_age(fit_dir: Path) -> Optional[float]:
    hb = fit_dir / "HEARTBEAT"
    if not hb.is_file():
        return None
    try:
        return time.time() - json.loads(hb.read_text())["at"]
    except Exception:  # noqa: BLE001
        return time.time() - hb.stat().st_mtime


def reserve_fit_dir(fit_dir: Path, lease_timeout: float = LEASE_TIMEOUT_SECONDS) -> Path:
    fit_dir.mkdir(parents=True, exist_ok=True)
    lock = fit_dir / LOCK_FILE
    if lock.exists():
        age_lock = time.time() - lock.stat().st_mtime
        age_hb = _heartbeat_age(fit_dir)
        fresh = (age_hb is not None and age_hb < lease_timeout) or age_lock < lease_timeout
        if fresh:
            raise LeasedElsewhere(f"{fit_dir.name}: lease held ({lock.read_text()[:80]})")
        reclaimed = fit_dir / "LEASE_RECLAIMED.log"
        with open(reclaimed, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.time(), "stale_lock": lock.read_text()[:200], "lock_age": age_lock, "heartbeat_age": age_hb}) + "\n")
        lock.unlink()
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "at": time.time()}).encode())
    os.close(fd)
    return lock


def _record_status(fit_dir: Path) -> Optional[str]:
    p = fit_dir / "RUN_RECORD.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))["status_and_attempts"]["status"]
    except Exception:  # noqa: BLE001
        return None


def run_queue(job_files: Sequence[Path], *, concurrency: int, python: str = sys.executable, extra_env: Optional[Dict[str, str]] = None,
              poll_seconds: float = 2.0, log_dir: Optional[Path] = None, ledger_path: Optional[Path] = None,
              lease_timeout: float = LEASE_TIMEOUT_SECONDS, halt_file: Optional[Path] = None) -> Dict[str, Dict]:
    """``halt_file`` (visibility gate, 2026-09-17): once it exists no further job is launched — pending jobs are recorded as
    HALTED, running fits complete normally. Removing the file and re-running the stage resumes (completed fits are skipped)."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    env = dict(os.environ, **(extra_env or {}))
    ledger = QuotaLedger(ledger_path) if ledger_path is not None else None
    pending = list(job_files)
    running: Dict[str, Dict] = {}
    status: Dict[str, Dict] = {}

    def finish(jf: str, info: Dict, rc: int) -> None:
        info["log"].close()
        st = _record_status(info["fit_dir"])
        ok = rc == 0 and st == "COMPLETED"
        if ledger is not None and info.get("reserved"):
            ledger.complete(info["fit_id"], ok)
        try:
            info["lock"].unlink()
        except FileNotFoundError:
            pass
        status[jf].update(finished=time.time(), returncode=rc, record_status=st)

    while pending or running:
        if halt_file is not None and pending and Path(halt_file).is_file():
            for jf in pending:
                status[str(jf)] = {"started": None, "finished": time.time(), "returncode": None, "record_status": _record_status(Path(json.loads(Path(jf).read_text(encoding="utf-8"))["out_dir"])),
                                   "note": f"HALTED: {halt_file}"}
            pending = []
        while pending and len(running) < concurrency:
            jf = pending.pop(0)
            spec = json.loads(Path(jf).read_text(encoding="utf-8"))
            fit_dir = Path(spec["out_dir"])
            fit_id, line = spec["fit_job"]["fit_id"], spec["fit_job"]["budget_line"]
            if _record_status(fit_dir) == "COMPLETED":
                status[str(jf)] = {"started": time.time(), "finished": time.time(), "returncode": 0, "record_status": "COMPLETED", "note": "SKIPPED_ALREADY_COMPLETED"}
                continue
            try:
                lock = reserve_fit_dir(fit_dir, lease_timeout)
            except LeasedElsewhere as exc:
                status[str(jf)] = {"started": time.time(), "finished": time.time(), "returncode": None, "record_status": _record_status(fit_dir), "note": f"LEASED_ELSEWHERE: {exc}"}
                continue
            reserved = False
            if ledger is not None:
                try:
                    r = ledger.reserve(fit_id, line)
                    reserved = r["status"] == "RESERVED"
                except QuotaExceeded as exc:
                    lock.unlink()
                    status[str(jf)] = {"started": time.time(), "finished": time.time(), "returncode": None, "record_status": _record_status(fit_dir), "note": f"QUOTA_REFUSED: {exc}"}
                    continue
            log = open((log_dir or Path(jf).parent) / (Path(jf).stem + ".log"), "ab")
            proc = subprocess.Popen([python, "-m", "mhguard.p8j1.fit_one", "--job", str(jf)], stdout=log, stderr=subprocess.STDOUT, env=env)
            running[str(jf)] = {"proc": proc, "log": log, "lock": lock, "fit_dir": fit_dir, "fit_id": fit_id, "reserved": reserved}
            status[str(jf)] = {"started": time.time(), "pid": proc.pid}
        for jf, info in list(running.items()):
            rc = info["proc"].poll()
            if rc is not None:
                finish(jf, info, rc)
                del running[jf]
            else:
                age = _heartbeat_age(info["fit_dir"])
                if age is not None and age > lease_timeout:
                    status[jf]["stale_heartbeat_seconds"] = age
        if running:
            time.sleep(poll_seconds)
    return status
