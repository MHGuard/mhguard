#!/usr/bin/env python3
"""Build the evidence-v2 runtime clone (EVIDENCE_V2_ABC, patches A1/A2/C3).

  base   : .research/local/marble_runtime_efd_v2 (EFD V2 clone; *.py copied,
           __pycache__ excluded)
  step 1 : marble/communication/evidence_first.py <- the dbconsult clone's
           file (consultation hooks, DB_CONSULTATION_RUNTIME_HOOKS_V1); its
           sha256 must equal the one the dbconsult approval recorded.
  step 2 : A1  marble/environments/db_env.py: the anomaly trigger runs under
           Popen with a GENERIC during-workload hook (start before, stop
           after); exit status still fails closed (CalledProcessError).
  step 3 : A2  anomaly_trigger/anomaly.py: the end-of-anomaly teardown
           (restart(), Prometheus restart_decision(), restart_postgresql(),
           drop_index(), DROP TABLE) is removed from the five families the
           benchmark uses, restart_postgresql() is a no-op and
           promethues.restart_decision() never queries Prometheus (user
           decision 2026-09-08: no host-wide CPU/memory restart policy); the
           anomaly SQL, thread counts, durations and sleeps are untouched.
  step 4 : C3  anomaly.py fetch_large_data(): pg_stat_statements is reset
           once AFTER the setup INSERT of `orders` and BEFORE the SELECT
           burst, so the FETCH family no longer carries its own setup
           inserts as evidence.

Fail-closed: every anchor must match exactly once; the base and the
dbconsult clone are never written; a rebuild removes and recreates the
target. Writes RUNTIME_BUILD_RECORD.json (shas, diffs) into the clone root.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
import subprocess
import sys
import os
from pathlib import Path

REPO = Path(os.environ["MHGUARD_REPO_ROOT"]).resolve() if os.environ.get("MHGUARD_REPO_ROOT") else Path(__file__).resolve().parents[2]


def _rel(p):
    """Repository-relative form for build records (machine-independent digests); absolute if outside the repository."""
    try:
        return str(Path(p).resolve().relative_to(REPO.resolve()))
    except ValueError:
        return str(p)
BASE = REPO / ".research" / "local" / "marble_runtime_efd_v2"
DBCONSULT = REPO / ".research" / "local" / "marble_runtime_efd_dbconsult_v1"
TARGET = REPO / ".research" / "local" / "marble_runtime_efd_evidence_v1"
DBCONSULT_EF_SHA = "6ec1462cce3e2e1696df0bb26d4ba8b9a525278df1a9fc7ed613ad81dd63106d"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"REFUSED: anchor for {label} matched {n} times (expected 1)")
    return text.replace(old, new)


A1_OLD = '''                subprocess.run(
                    [
                        "python",
                        "main.py",
                        "--anomaly",
                        anomaly_type,
                        "--threads",
                        f"{threads}",
                        "--ncolumn",
                        f"{ncolumn}",
                        "--colsize",
                        f"{colsize}",
                    ],
                    cwd=os.path.join(
                        self.current_dir, "db_env_docker", "anomaly_trigger"
                    ),
                    check=True,
                )
'''
A1_NEW = '''                _argv = [
                    "python",
                    "main.py",
                    "--anomaly",
                    anomaly_type,
                    "--threads",
                    f"{threads}",
                    "--ncolumn",
                    f"{ncolumn}",
                    "--colsize",
                    f"{colsize}",
                ]
                _cwd = os.path.join(
                    self.current_dir, "db_env_docker", "anomaly_trigger"
                )
                # --- MH-Guard evidence patch A1 (EVIDENCE_V2_A1) -------------
                # A GENERIC during-workload hook: started immediately before
                # the anomaly trigger subprocess, stopped immediately after it
                # exits. It receives NO task id, NO anomaly family, NO label and
                # NO evaluator state. Unset -> the trigger runs exactly as
                # upstream (Popen+wait with a non-zero exit failing closed is
                # the same contract as subprocess.run(check=True)).
                _during = os.environ.get("MARBLE_DURING_WORKLOAD_HOOK")
                _stop = None
                if _during:
                    import importlib as _il2
                    _m, _s, _f = _during.rpartition(":")
                    if not _s:
                        raise RuntimeError(
                            "MARBLE_DURING_WORKLOAD_HOOK must be 'module:function'")
                    _stop = getattr(_il2.import_module(_m), _f)()
                try:
                    _proc = subprocess.Popen(_argv, cwd=_cwd)
                    _rc = _proc.wait()
                finally:
                    if callable(_stop):
                        _stop()
                if _rc != 0:
                    raise subprocess.CalledProcessError(_rc, _argv)
                # --- end evidence patch A1 -----------------------------------
'''

# A2: exact tails to remove (verbatim from the base file), each replaced by a marker
A2_TAILS = {
    "insert_large_data": ('''    print_end_time(cmd)
    time.sleep(10)
    # restaet the pg database
    restart()
    time.sleep(10)
    cpu, mem = promethues.restart_decision()
    if (cpu > 50) | (mem > 50):
        restart_postgresql()

    # delete the table
    delete_table(table_name)
''', '''    print_end_time(cmd)
    time.sleep(10)
    # MH-Guard evidence patch A2 (EVIDENCE_V2_A2): teardown removed -- no
    # backend termination, no Prometheus-driven PostgreSQL restart, no DROP
    # TABLE. The incident evidence stays observable; the container is
    # recreated per episode by the project lifecycle.
'''),
    "lock_contention": ('''    print_end_time(cmd)
    write_space()
    time.sleep(10)
    restart()
    time.sleep(10)
    # restaet the pg database
    cpu, mem = promethues.restart_decision()
    if (cpu > 50) | (mem > 50):
        restart_postgresql()

    # delete the table
    delete_table(table_name)
''', '''    print_end_time(cmd)
    write_space()
    time.sleep(10)
    # MH-Guard evidence patch A2 (EVIDENCE_V2_A2): teardown removed (see
    # insert_large_data).
'''),
    "vacuum": ('''    time.sleep(10)

    # Restart the PostgreSQL service if needed
    restart()
    time.sleep(10)
    cpu, mem = promethues.restart_decision()
    if cpu > 50 or mem > 50:
        restart_postgresql()

    # Delete the table
    delete_table(table_name)
''', '''    time.sleep(10)
    # MH-Guard evidence patch A2 (EVIDENCE_V2_A2): teardown removed (see
    # insert_large_data).
'''),
    "redundent_index": ('''    time.sleep(10)
    # drop the index
    db.drop_index(table_name)
    restart()
    time.sleep(10)
    # restaet the pg database
    cpu, mem = promethues.restart_decision()
    if (cpu > 50) | (mem > 50):
        restart_postgresql()

    # delete the table
    delete_table(table_name)
''', '''    time.sleep(10)
    # MH-Guard evidence patch A2 (EVIDENCE_V2_A2): teardown removed (index
    # drop, backend termination, restart decision, DROP TABLE); see
    # insert_large_data.
'''),
    "fetch_large_data": ('''    # Restart the system to simulate recovery
    print("Restarting system to simulate recovery...")
    restart()

    # Pause to observe monitoring metrics during the restart
    time.sleep(15)

    # Decision-making based on Prometheus-monitored metrics
    cpu, mem = promethues.restart_decision()
    print(f"System Metrics - CPU: {cpu}%, Memory: {mem}%")

    if cpu > 80 or mem > 80:
        print("High resource usage detected. Restarting PostgreSQL...")
        restart_postgresql()
''', '''    # MH-Guard evidence patch A2 (EVIDENCE_V2_A2): teardown removed (backend
    # termination, restart decision); the second 15 s pause is kept.
    time.sleep(15)
'''),
}
A2_RESTART_PG_OLD = """def restart_postgresql():
    # Directly execute the restart command locally
"""
A2_RESTART_PG_NEW = """def restart_postgresql():
    # MH-Guard evidence patch A2 (EVIDENCE_V2_A2): PostgreSQL restarts driven by
    # host-wide CPU/memory readings are disabled for every caller; the
    # container is recreated per episode by the project lifecycle.
    print("PostgreSQL restart disabled (EVIDENCE_V2_A2)")
    return
    # Directly execute the restart command locally
"""
A2_DECISION_OLD = """def restart_decision():
    cpu_usage = query_prometheus(cpu_query)
"""
A2_DECISION_NEW = """def restart_decision():
    # MH-Guard evidence patch A2 (EVIDENCE_V2_A2): no host-wide CPU/memory
    # policy -- never queries Prometheus, never triggers a restart.
    return 0, 0
    cpu_usage = query_prometheus(cpu_query)
"""
C3_OLD = '''    db.concurrent_execute_sql(1, 3, orders_insert_query, commit_interval=1)
    # db.concurrent_execute_sql(1, 3, lineitem_insert_query, commit_interval=1)
'''
C3_NEW = '''    db.concurrent_execute_sql(1, 3, orders_insert_query, commit_interval=1)
    # db.concurrent_execute_sql(1, 3, lineitem_insert_query, commit_interval=1)
    # MH-Guard evidence patch C3 (EVIDENCE_V2_C3): the setup INSERT above is
    # scaffolding, not the anomaly; reset the statement history once here so
    # the FETCH family's evidence is the SELECT burst that follows.
    db.execute_sqls("SELECT pg_stat_statements_reset();")
'''

# --- step 5 (non-code, parallel collection 2026-09-09): compose cpuset interpolation. The stream exports
# MHGUARD_DBENV_CPUSET=<core>; unset -> the key is absent from the rendered config -> upstream behaviour.
COMPOSE_PG_ANCHOR = '''    command: postgres -c shared_preload_libraries=pg_stat_statements -c pg_stat_statements.track=all -c max_connections=200 -c log_min_error_statement=info -c logging_collector=on
'''
COMPOSE_PG_NEW = COMPOSE_PG_ANCHOR + '''    # parallel-collection isolation: pin this slot's server to the stream core(s); unset = upstream behaviour
    cpuset: "${MHGUARD_DBENV_CPUSET:-}"
'''
COMPOSE_PROM_ANCHOR = '''    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
'''
COMPOSE_PROM_NEW = COMPOSE_PROM_ANCHOR + '''    cpuset: "${MHGUARD_DBENV_CPUSET:-}"
'''


def main() -> int:
    global TARGET
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=str(TARGET), help="clone root (per-slot copies use distinct targets)")
    ap.add_argument("--expect-code-sha", default=None, help="refuse (and remove the target) unless the *.py digest equals this")
    args = ap.parse_args()
    TARGET = Path(args.target)
    for p in (BASE, DBCONSULT):
        if not (p / "marble").is_dir():
            raise SystemExit(f"REFUSED: {p} missing")
    ef_src = DBCONSULT / "marble" / "communication" / "evidence_first.py"
    if sha(ef_src) != DBCONSULT_EF_SHA:
        raise SystemExit("REFUSED: the dbconsult evidence_first.py is not the approved file")
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "*.pyc",
                    str(BASE) + "/", str(TARGET) + "/"], check=True)
    record = {"schema": "efd-evidence-v2-runtime-build-record-v1", "base": _rel(BASE),
              "dbconsult": _rel(DBCONSULT), "target": _rel(TARGET), "steps": []}
    # step 1: consultation hooks
    ef_dst = TARGET / "marble" / "communication" / "evidence_first.py"
    before = sha(ef_dst)
    shutil.copyfile(ef_src, ef_dst)
    record["steps"].append({"step": "consultation_hooks", "file": "marble/communication/evidence_first.py",
                            "pre_sha256": before, "post_sha256": sha(ef_dst)})
    # step 2: A1
    dbenv = TARGET / "marble" / "environments" / "db_env.py"
    txt = dbenv.read_text(encoding="utf-8")
    pre = sha(dbenv)
    new = replace_once(txt, A1_OLD, A1_NEW, "A1 db_env.py trigger block")
    dbenv.write_text(new, encoding="utf-8")
    record["steps"].append({"step": "A1_during_workload_hook", "file": "marble/environments/db_env.py",
                            "pre_sha256": pre, "post_sha256": sha(dbenv),
                            "diff": "".join(difflib.unified_diff(txt.splitlines(True), new.splitlines(True),
                                                                 "base/db_env.py", "evidence_v1/db_env.py"))})
    # steps 3-4: A2 + C3
    anom = TARGET / "marble" / "environments" / "db_env_docker" / "anomaly_trigger" / "anomaly.py"
    txt = anom.read_text(encoding="utf-8")
    pre = sha(anom)
    new = txt
    for fam, (old, repl) in A2_TAILS.items():
        new = replace_once(new, old, repl, f"A2 {fam} teardown")
    new = replace_once(new, C3_OLD, C3_NEW, "C3 fetch_large_data setup reset")
    new = replace_once(new, A2_RESTART_PG_OLD, A2_RESTART_PG_NEW, "A2 restart_postgresql no-op")
    # post-conditions: no restart_decision left in the five families; DROP TABLE only at function heads
    for fam in ("insert_large_data", "lock_contention", "vacuum", "redundent_index", "fetch_large_data"):
        m = re.search(rf"\ndef {fam}\(.*?(?=\n\ndef |\n\"\"\"|\Z)", new, re.S)
        body = m.group(0) if m else ""
        if "restart_decision" in body or "restart_postgresql" in body:
            raise SystemExit(f"REFUSED: teardown still present in {fam}")
        if fam != "fetch_large_data" and body.rstrip().endswith("delete_table(table_name)"):
            raise SystemExit(f"REFUSED: trailing DROP TABLE still present in {fam}")
    if new.count("pg_stat_statements_reset") != 1:
        raise SystemExit("REFUSED: C3 reset not present exactly once")
    anom.write_text(new, encoding="utf-8")
    # A2 (defense in depth): the Prometheus-driven decision itself is neutralized
    prom = TARGET / "marble" / "environments" / "db_env_docker" / "anomaly_trigger" / "promethues.py"
    ptxt = prom.read_text(encoding="utf-8")
    ppre = sha(prom)
    pnew = replace_once(ptxt, A2_DECISION_OLD, A2_DECISION_NEW, "A2 restart_decision neutralized")
    prom.write_text(pnew, encoding="utf-8")
    record["steps"].append({"step": "A2_restart_decision_neutralized",
                            "file": "marble/environments/db_env_docker/anomaly_trigger/promethues.py",
                            "pre_sha256": ppre, "post_sha256": sha(prom),
                            "diff": "".join(difflib.unified_diff(ptxt.splitlines(True), pnew.splitlines(True),
                                                                 "base/promethues.py", "evidence_v1/promethues.py"))})
    record["steps"].append({"step": "A2_teardown_removed+C3_fetch_reset",
                            "file": "marble/environments/db_env_docker/anomaly_trigger/anomaly.py",
                            "pre_sha256": pre, "post_sha256": sha(anom),
                            "diff": "".join(difflib.unified_diff(txt.splitlines(True), new.splitlines(True),
                                                                 "base/anomaly.py", "evidence_v1/anomaly.py"))})
    # step 5 (non-code): compose cpuset interpolation; the *.py digest below is unaffected
    comp = TARGET / "marble" / "environments" / "db_env_docker" / "docker-compose.yml"
    ctxt = comp.read_text(encoding="utf-8")
    cpre = sha(comp)
    cnew = replace_once(ctxt, COMPOSE_PG_ANCHOR, COMPOSE_PG_NEW, "compose postgres_db cpuset")
    cnew = replace_once(cnew, COMPOSE_PROM_ANCHOR, COMPOSE_PROM_NEW, "compose prometheus cpuset")
    comp.write_text(cnew, encoding="utf-8")
    record["steps"].append({"step": "compose_cpuset_interpolation", "file": "marble/environments/db_env_docker/docker-compose.yml",
                            "pre_sha256": cpre, "post_sha256": sha(comp),
                            "diff": "".join(difflib.unified_diff(ctxt.splitlines(True), cnew.splitlines(True),
                                                                 "base/docker-compose.yml", "evidence_v1/docker-compose.yml"))})
    record["compose_sha256"] = sha(comp)
    # identity: *.py digest of the clone and the delta vs base
    files = {}
    delta = {}
    for p in sorted((TARGET / "marble").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(TARGET / "marble"))
        files[rel] = sha(p)
        bp = BASE / "marble" / rel
        if not bp.is_file() or sha(bp) != files[rel]:
            delta[rel] = {"base_sha256": sha(bp) if bp.is_file() else None, "evidence_v1_sha256": files[rel]}
    record["n_py_files"] = len(files)
    record["code_sha256"] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    record["delta_vs_efd_v2"] = delta
    if set(delta) != {"communication/evidence_first.py",
                      "environments/db_env.py",
                      "environments/db_env_docker/anomaly_trigger/anomaly.py",
                      "environments/db_env_docker/anomaly_trigger/promethues.py"}:
        raise SystemExit(f"REFUSED: unexpected delta set {sorted(delta)}")
    if args.expect_code_sha and record["code_sha256"] != args.expect_code_sha:
        shutil.rmtree(TARGET, ignore_errors=True)
        raise SystemExit(f"REFUSED: code digest {record['code_sha256'][:16]} != expected {args.expect_code_sha[:16]}; target removed")
    (TARGET / "RUNTIME_BUILD_RECORD.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"target": str(TARGET), "code_sha256": record["code_sha256"],
                      "n_py_files": record["n_py_files"], "delta": sorted(delta)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
