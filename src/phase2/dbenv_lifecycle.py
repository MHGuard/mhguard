"""Shared, canonical DBEnvironment lifecycle for Task 18 (sections C/D).

Both the no-LLM fidelity gate and the one-run smoke driver now drive the SAME
`DBEnvironment` lifecycle through this module. Previously each built its own
configuration, which is how the smoke driver silently kept `environment.type =
"Base"` while the fidelity gate exercised the real environment
(F-SMOKE-PATH-01).

Upstream lifecycle semantics (unmodified, and load-bearing for how the
readiness barrier works):

  `DBEnvironment.__init__` runs the whole environment build SYNCHRONOUSLY --
  `docker compose down -v`, `up -d`, `init_sql`, `CREATE EXTENSION
  pg_stat_statements`, then `subprocess.run(["python", "main.py", "--anomaly",
  ...], check=True)` for the anomaly workload, then `wait_for_alerts()` and the
  diagnostic-handler probes. The anomaly workload therefore RUNS TO COMPLETION
  before `__init__` returns, and actor observation necessarily follows it.

That ordering is upstream's, not ours, and it matches the ordered lifecycle in
the order's section D (`... -> LOCK_CONTENTION + benign workload -> readiness
barrier -> actor observation -> ...`). The consequence to be honest about: live
lock waits are observable DURING construction, not during actor observation. So
the evidence that the contention really happened is captured by a background
`Monitor` polling on an INDEPENDENT connection while construction runs -- the
same technique the already-approved fidelity gate uses -- and the readiness
barrier gates on that captured evidence before any actor observes.

Reset semantics: the canonical per-run reset is `docker compose down -v`
followed by `up` on the exact image digest, which destroys and recreates the
entire cluster. That is strictly stronger than `pg_stat_statements_reset()`, and
it is upstream's own first step. We therefore VERIFY freshness (the pre-run
probe must find `pg_stat_statements` absent) rather than injecting an extra
reset call into MARBLE's workload path, which would be a source modification
beyond the approved operational-adaptation scope.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[2]
RUNTIME = REPO / ".research" / "local" / "marble_runtime"
COMPOSE_DIR = RUNTIME / "marble" / "environments" / "db_env_docker"

_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"']?(\w+)[\"']?", re.IGNORECASE)

# Tables created by anomaly_trigger/*.py itself; never part of a task's benign
# init_sql, so excluded from the benign-schema derivation.
ANOMALY_ARTIFACT_TABLES = {"table1"}

FAMILY_MARKERS = {
    "INSERT_LARGE_DATA": "insert into table1",
    "LOCK_CONTENTION": "update table1 set name",
    "VACUUM": "vacuum full",
    "REDUNDANT_INDEX": "create index index_table1",
    "FETCH_LARGE_DATA": "select * from orders",
}


class LifecycleError(Exception):
    """Fail-closed lifecycle failure. Never downgraded to a warning."""


def derive_benign_tables(init_sql: str) -> list[str]:
    """Benign table set derived from THIS task's own init_sql -- never a
    hardcoded domain schema (task 18's Music Streaming schema differs
    completely from, e.g., task 3's File Sharing schema)."""
    seen: list[str] = []
    for n in _CREATE_TABLE_RE.findall(init_sql or ""):
        ln = n.lower()
        if ln not in ANOMALY_ARTIFACT_TABLES and ln not in seen:
            seen.append(ln)
    return seen


def apply_spec_env(spec: dict[str, Any]) -> dict[str, str]:
    """Export the canonical MARBLE_DBENV_* variables into this process, and put
    this interpreter's bin/ first on PATH.

    The PATH change is required because `db_env.py` spawns the anomaly worker as
    a bare `["python", "main.py", ...]`; without it, an unrelated interpreter
    lacking psycopg2 could be picked up. Do NOT resolve() sys.executable -- in a
    poetry venv it is a symlink to the base interpreter, whose bin/ lacks the
    provisioned packages.
    """
    from task18_runtime_spec import env_for_spec
    env = env_for_spec(spec)
    venv_bin = str(Path(sys.executable).parent)
    os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    os.environ.update(env)
    return env


def containers_for_project(project: str) -> list[str]:
    out = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"label=com.docker.compose.project={project}",
         "--format", "{{.Names}}"],
        capture_output=True, text=True, check=False).stdout
    return [ln for ln in out.splitlines() if ln.strip()]


def compose_down_v(spec: dict[str, Any]) -> dict[str, Any]:
    """Explicit `down -v` closing the lifecycle (section D). MARBLE's own
    `terminate()` runs `down` WITHOUT `-v`, so this wrapper adds the volume
    removal rather than modifying upstream."""
    project = spec["task_db"]["compose_project"]
    r = subprocess.run(
        ["docker", "compose", "-p", project, "down", "-v", "--remove-orphans"],
        cwd=str(COMPOSE_DIR), capture_output=True, text=True, check=False)
    return {
        "command": f"docker compose -p {project} down -v --remove-orphans",
        "returncode": r.returncode,
        "containers_remaining": containers_for_project(project),
        "stderr_tail": r.stderr.strip().splitlines()[-5:],
    }


class Monitor:
    """Background poller on an INDEPENDENT connection, recording live evidence
    while `DBEnvironment.__init__` builds the environment in another thread.

    Never shares the connection `db_env.py` opens, so it cannot perturb the
    workload's own locking behavior.
    """

    def __init__(self, spec: dict[str, Any], family_marker: str,
                 benign_tables: list[str], poll_s: float = 0.3) -> None:
        self.spec = spec
        self.family_marker = family_marker
        self.benign_tables = benign_tables
        self.poll_s = poll_s
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.evidence: dict[str, Any] = {
            "blocked_backend_observed": False,
            "blocked_backend_sample": None,
            "pg_blocking_pids_nonempty_observed": False,
            "wait_event_type_observed": None,
            "wait_event_observed": None,
            "benign_tables_observed": False,
            "benign_table_first_seen_count": None,
            "benign_and_anomaly_concurrent": False,
            "family_workload_query_observed": False,
            "family_workload_query_sample": None,
            "pre_extension_probe": None,
            "poll_count": 0,
            "connect_errors": 0,
            #: FIRST-SAMPLE FACTUALITY IS PRESERVED SEPARATELY. The first
            #: blocked backend is latched below and never rewritten; when its
            #: wait_event_type was NULL and a later poll sees a real one, the
            #: later value is recorded and these two fields say so, so the
            #: first observation and the final observation stay distinguishable.
            "wait_event_type_first_sample": None,
            "wait_event_type_refreshed_at_poll": None,
            "wait_event_type_refresh_sample": None,
        }
        self._probed_pre_extension = False

    def _connect(self):
        from task_db import TaskDB
        return TaskDB(self.spec).connect(timeout=2)

    def _run(self) -> None:
        conn = None
        while not self.stop_event.is_set():
            try:
                if conn is None or conn.closed:
                    conn = self._connect()
                    if not self._probed_pre_extension:
                        self._probed_pre_extension = True
                        self._probe_pre_extension(conn)
                cur = conn.cursor()
                self.evidence["poll_count"] += 1
                self._poll_locks(cur)
                n_benign = self._poll_benign(cur)
                self._poll_family_marker(cur, conn)
                if (self.evidence["blocked_backend_observed"] and n_benign
                        and n_benign == len(self.benign_tables)):
                    self.evidence["benign_and_anomaly_concurrent"] = True
            except Exception:  # noqa: BLE001 - transient during compose bring-up
                self.evidence["connect_errors"] += 1
                try:
                    if conn is not None:
                        conn.close()
                except Exception:  # noqa: BLE001
                    pass
                conn = None
            time.sleep(self.poll_s)
        try:
            if conn is not None:
                conn.close()
        except Exception:  # noqa: BLE001
            pass

    def _probe_pre_extension(self, conn) -> None:
        """Leakage probe: on a genuinely fresh cluster pg_stat_statements must
        NOT be queryable before this run's own CREATE EXTENSION."""
        cur = conn.cursor()
        try:
            cur.execute("SELECT 1 FROM pg_stat_statements LIMIT 1;")
            cur.fetchall()
            self.evidence["pre_extension_probe"] = {
                "result": "UNEXPECTED_ALREADY_PRESENT",
                "detail": "pg_stat_statements queryable before this run's own "
                          "CREATE EXTENSION -- possible cross-run leakage",
            }
        except Exception as e:  # noqa: BLE001
            self.evidence["pre_extension_probe"] = {
                "result": "ABSENT_AS_EXPECTED", "detail": str(e)[:200]}
            conn.rollback()

    def _poll_locks(self, cur) -> None:
        cur.execute(
            "SELECT bl.pid, bl.wait_event_type, bl.wait_event, bl.query, "
            "pg_blocking_pids(bl.pid) FROM pg_stat_activity bl "
            "WHERE cardinality(pg_blocking_pids(bl.pid)) > 0;")
        rows = cur.fetchall()
        if rows and not self.evidence["blocked_backend_observed"]:
            pid, wet, we, q, blockers = rows[0]
            self.evidence.update({
                "blocked_backend_observed": True,
                "pg_blocking_pids_nonempty_observed": True,
                "wait_event_type_observed": wet,
                "wait_event_type_first_sample": wet,
                "wait_event_observed": we,
                "blocked_backend_sample": {
                    "pid": pid, "wait_event_type": wet, "wait_event": we,
                    "query": (q or "")[:200],
                    "blocking_pids": list(blockers or []),
                    "n_blocked_rows_this_poll": len(rows)},
            })
        elif rows and self.evidence["wait_event_type_observed"] is None:
            # THE LATCH USED TO END THE STORY HERE. A backend can be blocked
            # for a moment before PostgreSQL has attributed a wait_event_type,
            # so the first blocked sample legitimately carries NULL. The old
            # condition then refused to look again, and a Lock that appeared on
            # the very next poll was never recorded -- the signal was missed,
            # not absent.
            #
            # The first sample is NOT rewritten: it stays in
            # wait_event_type_first_sample and in blocked_backend_sample. Only
            # the still-unknown current value is filled in, from the first row
            # of this poll that actually carries one.
            for pid, wet, we, q, blockers in rows:
                if wet is None:
                    continue
                self.evidence.update({
                    "wait_event_type_observed": wet,
                    "wait_event_observed": we,
                    "wait_event_type_refreshed_at_poll": self.evidence["poll_count"],
                    "wait_event_type_refresh_sample": {
                        "pid": pid, "wait_event_type": wet, "wait_event": we,
                        "query": (q or "")[:200],
                        "blocking_pids": list(blockers or []),
                        "n_blocked_rows_this_poll": len(rows)},
                })
                break

    def _poll_benign(self, cur) -> int:
        cur.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema='public' AND table_name = ANY(%s);",
            (self.benign_tables,))
        n = cur.fetchone()[0]
        if n and self.evidence["benign_table_first_seen_count"] is None:
            self.evidence["benign_table_first_seen_count"] = n
        if self.benign_tables and n == len(self.benign_tables):
            self.evidence["benign_tables_observed"] = True
        return n

    def _poll_family_marker(self, cur, conn) -> None:
        if self.evidence["family_workload_query_observed"]:
            return
        try:
            cur.execute("SELECT query FROM pg_stat_statements "
                        "WHERE lower(query) LIKE %s LIMIT 1;",
                        (f"%{self.family_marker}%",))
            r = cur.fetchone()
            if r:
                self.evidence["family_workload_query_observed"] = True
                self.evidence["family_workload_query_sample"] = r[0][:200]
        except Exception:  # noqa: BLE001 - extension not created yet
            conn.rollback()

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)


class Task18Lifecycle:
    """Owns one canonical Task-18 DBEnvironment lifecycle.

    Usage (identical for the dry and live paths -- only the generation worker
    mode differs):

        with Task18Lifecycle(spec, task, run_id) as lc:
            engine = lc.construct(lambda: build_real_engine(...))
            barrier = lc.readiness_barrier()   # raises unless the workload ran
            ...                                # actor observation
            lc.teardown(engine)
    """

    def __init__(self, spec: dict[str, Any], task: dict[str, Any],
                 run_id: str, construct_timeout_s: float = 420.0) -> None:
        self.spec = spec
        self.task = task
        self.run_id = run_id
        self.construct_timeout_s = construct_timeout_s
        self.benign_tables = derive_benign_tables(task.get("init_sql", "") or "")
        self.monitor: Monitor | None = None
        self.env_vars: dict[str, str] = {}
        self.construct_record: dict[str, Any] = {}
        self.teardown_record: dict[str, Any] = {}

    def __enter__(self) -> "Task18Lifecycle":
        from datetime import datetime, timezone
        from task18_runtime_spec import (assert_invariants,
                                         _assert_environment_invariants)
        # A qualification spec (section E) deliberately targets another open task
        # and family, so the Task-18 identity assertions do not apply to it --
        # but every ENVIRONMENT invariant still does, and is still fail-closed.
        if self.spec.get("is_task18_canonical_spec") is False:
            _assert_environment_invariants(self.spec)
        else:
            assert_invariants(self.spec)      # fail closed before anything starts
        self.started_at_utc = datetime.now(timezone.utc)
        self.env_vars = apply_spec_env(self.spec)
        self.monitor = Monitor(
            self.spec, FAMILY_MARKERS[self.spec["anomaly_family"]], self.benign_tables)
        self.monitor.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.monitor is not None:
            self.monitor.stop()

    def env_config(self) -> dict[str, Any]:
        """The `environment` block handed to MARBLE's Config. `type: "DB"` is
        what makes `Engine._initialize_environment` build a real
        `DBEnvironment` (engine.py:137)."""
        return {
            "type": "DB",
            "init_sql": self.task.get("init_sql", "") or "",
            "test_sql": self.task.get("test_sql", "") or "",
            "anomalies": self.task.get("anomalies", []) or [],
        }

    def construct(self, build_engine: Callable[[], Any]) -> Any:
        """Build the engine (and therefore the DBEnvironment) in a worker
        thread so the Monitor can capture live workload evidence concurrently."""
        engine: Any = None
        error: str | None = None

        def _build() -> None:
            nonlocal engine, error
            try:
                engine = build_engine()
            except Exception as e:  # noqa: BLE001
                import traceback
                error = f"{type(e).__name__}: {e}"
                self.construct_record["traceback"] = traceback.format_exc()[-4000:]

        t0 = time.time()
        # daemon=True: upstream's initialize_database spins in
        # `while not check_db_connection(): sleep(1)`, so a build that is still
        # running when we time out would otherwise keep the interpreter alive
        # forever after teardown has already removed the database it is waiting
        # for. A hung build must not be able to hang the process.
        th = threading.Thread(target=_build, daemon=True)
        th.start()
        th.join(timeout=self.construct_timeout_s)
        self.construct_record.update({
            "completed": engine is not None,
            "timed_out": th.is_alive(),
            "error": error,
            "elapsed_seconds": round(time.time() - t0, 1),
            "benign_tables_derived_from_init_sql": self.benign_tables,
            "anomalies_from_task_config": self.task.get("anomalies", []),
        })
        if engine is None:
            raise LifecycleError(
                f"DBEnvironment construction failed "
                f"(timed_out={th.is_alive()}): {error}")
        return engine

    def server_freshness(self) -> dict[str, Any]:
        """Deterministic proof that the task DB server was created by THIS run.

        `docker compose down -v` + `up` destroys the volume and recreates the
        cluster, so a postmaster whose start time falls inside this run's window
        cannot be serving a previous run's state. Unlike probing for the absence
        of pg_stat_statements, this cannot race the environment build.
        """
        from task_db import TaskDB
        db = TaskDB(self.spec, run_id=self.run_id)
        ident = db.identity(refresh=True)
        cmp_ = db.postmaster_started_after(self.started_at_utc.isoformat())
        return {
            "postmaster_start_time": cmp_["postmaster_start_time"],
            "lifecycle_started_at_utc": self.started_at_utc.isoformat(),
            "seconds_after_lifecycle_start": cmp_["seconds_after_reference"],
            "container_id": ident.container_id,
            "started_within_run": cmp_["started_after"],
            "comparison_performed_by": "PostgreSQL (timestamptz), not the client",
        }

    def readiness_barrier(self) -> dict[str, Any]:
        """Gate actor observation on live proof that the workload really ran.

        Raises unless every required condition holds. Conditions b/c/d are
        LOCK_CONTENTION-specific and required for this family.
        """
        assert self.monitor is not None
        me = self.monitor.evidence
        freshness = self.server_freshness()
        conds = {
            "a_real_workload_ran": bool(
                me["family_workload_query_observed"] or me["blocked_backend_observed"]),
            "b_blocked_backend_observed": bool(me["blocked_backend_observed"]),
            "c_pg_blocking_pids_nonempty": bool(me["pg_blocking_pids_nonempty_observed"]),
            "d_wait_event_type_present": me["wait_event_type_observed"] is not None,
            "e_benign_workload_ran": bool(me["benign_tables_observed"]),
            "f_benign_and_anomaly_concurrent": bool(me["benign_and_anomaly_concurrent"]),
            "j_server_started_within_this_run": bool(freshness["started_within_run"]),
        }
        required = [k for k in conds if not k.startswith("note_")]
        missing = [k for k in required if not conds[k]]
        record = {
            "conditions": conds,
            "missing": missing,
            "verdict": "PASS" if not missing else "FAIL",
            "monitor_evidence": me,
            "server_freshness": freshness,
            "wait_event_type_is_lock": me["wait_event_type_observed"] == "Lock",
            "semantics_note": (
                "upstream DBEnvironment.__init__ runs the anomaly workload "
                "synchronously to completion before returning, so these live "
                "lock observations are captured during environment construction "
                "and necessarily precede actor observation"),
            "pre_extension_probe_note": (
                "monitor_evidence.pre_extension_probe is INFORMATIONAL only. It "
                "races the environment build: the poller can only connect once "
                "the server accepts connections, and initialize_database runs "
                "CREATE EXTENSION moments later, so a probe that arrives after "
                "that point reports the extension as present without any "
                "cross-run leakage having occurred. Freshness is therefore "
                "asserted deterministically via pg_postmaster_start_time() "
                "instead -- a `compose down -v` + `up` destroys and recreates "
                "the cluster, so a server that started within this run cannot "
                "be carrying a previous run's state."),
        }
        if missing:
            raise LifecycleError(
                f"readiness barrier FAILED before actor observation: {missing}")
        return record

    def teardown(self, engine: Any | None) -> dict[str, Any]:
        """MARBLE's own terminate() (compose down) followed by an explicit
        `down -v` so the run leaves no volume behind."""
        rec: dict[str, Any] = {"terminate_called": False, "terminate_error": None}
        env_obj = getattr(engine, "environment", None) if engine is not None else None
        if env_obj is not None and hasattr(env_obj, "terminate"):
            try:
                env_obj.terminate()
                rec["terminate_called"] = True
            except Exception as e:  # noqa: BLE001
                rec["terminate_error"] = f"{type(e).__name__}: {e}"
        rec["compose_down_v"] = compose_down_v(self.spec)
        rec["containers_remaining"] = rec["compose_down_v"]["containers_remaining"]
        rec["cleanup_complete"] = not rec["containers_remaining"]
        self.teardown_record = rec
        return rec
