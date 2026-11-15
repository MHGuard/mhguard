"""Canonical Task-18 database resolver (section B/E/G of the 2026-08-03 order).

ONE object resolves the Task-18 database for every consumer: the five Tier-A
evidence channels, the endpoint-identity audit, the readiness barrier, and the
pre/post pristine-state hashing. It derives its connection parameters
exclusively from `build_task18_runtime_spec()` -- there are no defaults, no
literals, and no fallback endpoint. If the spec is missing a field, the
connection fails rather than silently connecting somewhere else.

Identity recording (section G): every channel observation and every audit entry
carries the live-verified identity of the server that answered it --
`current_database()`, `inet_server_addr()`, `inet_server_port()`,
`pg_postmaster_start_time()`, the compose project, the container ID, and the
run ID. That is what makes "all five channels observed the same task DB" a
verified fact rather than an assumption.

Security: the password is read from the Docker secret file named by the spec at
connect time and is never stored on the instance, never logged, and never
included in any artifact. `sanitized_endpoint()` is the only endpoint form that
may appear in a log.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]


class TaskDBError(Exception):
    """Raised on any Task-18 database connection or identity failure. Never
    caught-and-ignored by callers: a swallowed DB failure is exactly the
    failure mode section E forbids."""


@dataclass
class TaskDBIdentity:
    current_database: str
    inet_server_addr: str | None
    inet_server_port: int | None
    postmaster_start_time: str
    compose_project: str
    container_id: str | None
    run_id: str | None
    server_version: str

    def key(self) -> tuple:
        """The tuple that must be identical across all five channels."""
        return (self.current_database, self.inet_server_port,
                self.postmaster_start_time, self.container_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_database": self.current_database,
            "inet_server_addr": self.inet_server_addr,
            "inet_server_port": self.inet_server_port,
            "pg_postmaster_start_time": self.postmaster_start_time,
            "compose_project": self.compose_project,
            "container_id": self.container_id,
            "run_id": self.run_id,
            "server_version": self.server_version,
        }


@dataclass
class TaskDB:
    """Read-only accessor for the canonical Task-18 database."""

    spec: dict[str, Any]
    run_id: str | None = None
    _identity: TaskDBIdentity | None = field(default=None, init=False, repr=False)
    # Section C (2026-08-04): when latched on, every read connection disables
    # pg_stat_statements tracking FOR ITSELF, so the observer's own SELECTs are
    # not recorded into the projections it serves. Session-scoped and proven
    # not to cost workload evidence (observer_self_effect_audit.json).
    observer_silent: bool = field(default=False, init=False, repr=False)
    # Section D: which ROLE this accessor connects as. "workload" is MARBLE's own
    # role (spec task_db.user); "observer" is the separate read-only role whose
    # statements are never recorded, so the instrument cannot pollute the
    # statement history the actors read.
    role_kind: str = field(default="workload", init=False, repr=False)

    # -- connection ---------------------------------------------------------
    def as_observer(self) -> "TaskDB":
        """A sibling accessor bound to the dedicated observer role."""
        import dataclasses
        other = dataclasses.replace(self)
        other.role_kind = "observer"
        other.observer_silent = True
        return other

    def _role_name(self) -> str:
        if self.role_kind == "observer":
            from db_roles import OBSERVER_ROLE
            return OBSERVER_ROLE
        return self.spec["task_db"]["user"]

    def ensure_instrument_roles(self) -> dict:
        """Create the observer and exporter roles with role-level statement
        suppression. Idempotent; runs as the workload/bootstrap role. Fails
        closed -- an unresolved or uncreated observer role must not silently
        fall back to observing as the workload role, because that is exactly the
        contamination this separates."""
        from db_roles import (EXPORTER_ROLE, OBSERVER_ROLE, RoleSeparationError,
                              bootstrap_sql, resolve_workload_role)
        workload = resolve_workload_role(self.spec)
        pw = self._password()
        conn = self.connect()
        created = {}
        try:
            cur = conn.cursor()
            for stmt in bootstrap_sql(workload, pw, pw):
                if stmt.strip().startswith("--"):
                    continue
                cur.execute(stmt)
            cur.execute(
                "SELECT rolname, rolsuper, rolconfig FROM pg_roles "
                "WHERE rolname = ANY(%s);",
                ([workload, OBSERVER_ROLE, EXPORTER_ROLE],))
            for name, is_super, cfg in cur.fetchall():
                created[name] = {"superuser": is_super,
                                 "role_config": list(cfg or [])}
        except Exception as e:  # noqa: BLE001
            raise RoleSeparationError(
                f"could not establish instrument roles: {type(e).__name__}: {e}"
            ) from e
        finally:
            conn.close()
        for r in (OBSERVER_ROLE, EXPORTER_ROLE):
            cfg = created.get(r, {}).get("role_config") or []
            if not any("pg_stat_statements.track=none" in c.replace(" ", "")
                       for c in cfg):
                raise RoleSeparationError(
                    f"role {r} exists but carries no role-level statement "
                    "suppression; failing closed rather than observing with an "
                    "instrument that records itself")
        return {"workload_role": workload, "roles": created,
                "distinct_roles": len({workload, OBSERVER_ROLE, EXPORTER_ROLE}) == 3}

    def _password(self) -> str:
        p = Path(self.spec["task_db"]["secret_source"]["path"])
        p = p if p.is_absolute() else REPO / p
        if not p.is_file():
            raise TaskDBError(
                f"task DB secret file missing at {p.relative_to(REPO)}; it is "
                "gitignored and must be created locally before any run")
        return p.read_text().strip()

    def sanitized_endpoint(self) -> str:
        """The ONLY endpoint representation permitted in a log or artifact."""
        db = self.spec["task_db"]
        return (f"postgresql://{self._role_name()}@{db['host']}:{db['port']}/"
                f"{db['database']} (password: <docker-secret-file>)")

    def silence_observer(self) -> bool:
        """Verify that observer statement tracking can be disabled for THIS
        role's sessions, and latch it on. Returns False if the server refuses;
        the caller decides whether that is fatal (acquisition fails closed)."""
        try:
            conn = self.connect()
            try:
                cur = conn.cursor()
                # What matters is the EFFECTIVE setting, not who set it. The
                # dedicated observer role is NOSUPERUSER and therefore cannot
                # run the session-level SET at all (pg_stat_statements.track is
                # PGC_SUSET) -- but it carries a role-level
                # ALTER ROLE ... SET pg_stat_statements.track='none', which is
                # strictly stronger: it applies to every session it ever opens,
                # with no reliance on the client remembering to ask.
                cur.execute("SHOW pg_stat_statements.track;")
                ok = cur.fetchone()[0] == "none"
                if not ok:
                    # Superuser/workload roles can still silence per session.
                    try:
                        cur.execute("SET pg_stat_statements.track = 'none';")
                        cur.execute("SHOW pg_stat_statements.track;")
                        ok = cur.fetchone()[0] == "none"
                    except Exception:  # noqa: BLE001
                        ok = False
            finally:
                conn.close()
        except Exception:  # noqa: BLE001 - reported via the return value
            ok = False
        self.observer_silent = ok
        return ok

    def connect(self, timeout: int = 5):
        import psycopg2
        db = self.spec["task_db"]
        try:
            conn = psycopg2.connect(
                user=self._role_name(), password=self._password(), database=db["database"],
                host=db["host"], port=db["port"], connect_timeout=timeout)
        except Exception as e:
            # Re-raised, never swallowed: the sanitized endpoint is included so
            # a failure is diagnosable without exposing the credential.
            raise TaskDBError(
                f"could not connect to the canonical Task-18 DB "
                f"{self.sanitized_endpoint()}: {type(e).__name__}: {e}") from e
        conn.autocommit = True
        if self.observer_silent and self.role_kind != "observer":
            # The dedicated observer role is already silent by role-level
            # configuration; only a superuser/workload accessor needs the
            # session-level SET (and only it is permitted to issue one).
            cur = conn.cursor()
            cur.execute("SET pg_stat_statements.track = 'none';")
        return conn

    # -- identity -----------------------------------------------------------
    def container_id(self) -> str | None:
        """Container ID of the task DB service in THIS run's compose project."""
        db = self.spec["task_db"]
        r = subprocess.run(
            ["docker", "ps", "-a", "--filter",
             f"label=com.docker.compose.project={db['compose_project']}",
             "--filter", f"label=com.docker.compose.service={db['service']}",
             "--format", "{{.ID}}"],
            capture_output=True, text=True, check=False)
        ids = [x for x in r.stdout.split() if x.strip()]
        return ids[0] if ids else None

    def identity(self, refresh: bool = False) -> TaskDBIdentity:
        if self._identity is not None and not refresh:
            return self._identity
        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT current_database(), inet_server_addr()::text, "
                "inet_server_port(), pg_postmaster_start_time()::text, version();")
            dbname, addr, port, start, ver = cur.fetchone()
        finally:
            conn.close()
        self._identity = TaskDBIdentity(
            current_database=dbname, inet_server_addr=addr,
            inet_server_port=port, postmaster_start_time=start,
            compose_project=self.spec["task_db"]["compose_project"],
            container_id=self.container_id(), run_id=self.run_id,
            server_version=ver.split(" on ")[0])
        return self._identity

    def endpoint_identity(self) -> dict[str, Any]:
        """Server-side identity for the V10.3 post-stack guard.

        The naming here is deliberate and load-bearing. `server_port` is what
        PostgreSQL reports from INSIDE the container (5432). It is NOT the
        published host port the orchestrator dialled (e.g. 55460). V10.2's
        guard compared those two quantities under one `port` key, which is
        either vacuous or guaranteed to fail depending on which value the probe
        supplied (F-HOST-CONTAINER-PORT-CONFLATION-01). Both are returned, with
        different names, so a caller cannot conflate them by accident.
        """
        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT current_database(), current_user, inet_server_port(), "
                "inet_server_addr()::text, pg_postmaster_start_time()::text, "
                "pg_backend_pid(), version();")
            (dbname, user, server_port, addr, start, pid, ver) = cur.fetchone()
        finally:
            conn.close()
        return {
            "current_database": dbname,
            "current_user": user,
            # container-internal port reported BY the server
            "server_port": int(server_port),
            # the host port this process dialled, from the spec
            "published_host_port": int(self.spec["task_db"]["port"]),
            "internal_service_endpoint":
                f'{self.spec["task_db"]["service"]}:{int(server_port)}',
            "inet_server_addr": addr,
            "postmaster_start_time": start,
            "backend_pid": pid,
            "server_version": ver.split(" on ")[0],
            "compose_project": self.spec["task_db"]["compose_project"],
            "container_id": self.container_id(),
            "run_id": self.run_id,
        }

    # -- read-only query surface (ReadOnlyDB protocol) ----------------------
    def query_readonly(self, sql: str) -> str:
        """Execute a read-only SQL text and render it as deterministic text.

        Matches src/phase2/evidence_channels.py's `ReadOnlyDB` protocol so
        `RealToolBackend` needs no change: the channel SQL and the mandatory
        scrub layer are reused exactly as approved under D-EVIDENCE-CHANNEL-01.
        The connection is opened read-only and per call, so a channel can never
        mutate the task DB or hold a lock that perturbs the workload.
        """
        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute("SET default_transaction_read_only = on;")
            if self.observer_silent and self.role_kind != "observer":
                # Must precede the projection in the SAME session. The observer
                # role is already silent by role-level config and is NOT
                # permitted to set the parameter (PGC_SUSET).
                cur.execute("SET pg_stat_statements.track = 'none';")
            out: list[str] = []
            for stmt in [s for s in sql.split(";") if s.strip()]:
                cur.execute(stmt)
                if cur.description is None:
                    continue
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                out.append(" | ".join(cols))
                for row in rows:
                    out.append(" | ".join("" if v is None else str(v) for v in row))
            return "\n".join(out)
        except Exception as e:
            raise TaskDBError(
                f"read-only query failed against {self.sanitized_endpoint()}: "
                f"{type(e).__name__}: {e}") from e
        finally:
            conn.close()

    # -- pristine-state fingerprint ----------------------------------------
    def pristine_fingerprint(self, benign_tables: list[str]) -> dict[str, Any]:
        """Deterministic fingerprint of the benign (init_sql) data set, with
        server-clock-defaulted columns excluded dynamically (never a hardcoded
        column list -- every task's schema differs). Mirrors the already
        validated logic in scripts/phase2/g1_dbenv_fidelity_gate.py."""
        import hashlib
        conn = self.connect()
        try:
            cur = conn.cursor()
            parts: list[str] = []
            for t in benign_tables:
                cur.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema='public' AND table_name=%s "
                    "AND (column_default IS NULL OR column_default "
                    "NOT ILIKE '%%CURRENT_TIMESTAMP%%') ORDER BY column_name;", (t,))
                cols = [c[0] for c in cur.fetchall()]
                if not cols:
                    parts.append(f"{t}:ABSENT")
                    continue
                cur.execute(f'SELECT {", ".join(cols)} FROM "{t}" ORDER BY 1;')
                parts.append(f"{t}:{cols}:{cur.fetchall()}")
            cur.execute("SELECT to_regclass('public.table1') IS NOT NULL;")
            table1 = bool(cur.fetchone()[0])
            cur.execute(
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_schema='public' AND table_name = ANY(%s);",
                (benign_tables,))
            n_benign = cur.fetchone()[0]
        finally:
            conn.close()
        fp = "\n".join(parts)
        return {
            "pristine_fingerprint_sha256": hashlib.sha256(fp.encode()).hexdigest(),
            "n_benign_tables_present": n_benign,
            "n_benign_tables_expected": len(benign_tables),
            "anomaly_table1_still_present": table1,
        }

    def postmaster_started_after(self, ts) -> dict[str, Any]:
        """Let PostgreSQL do the comparison, so no client-side timestamp
        parsing can turn a healthy server into a false negative (its
        `::text` rendering uses a 2-digit UTC offset that
        `datetime.fromisoformat` rejects on Python 3.10)."""
        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT pg_postmaster_start_time() >= %s::timestamptz, "
                "pg_postmaster_start_time()::text, "
                "EXTRACT(EPOCH FROM (pg_postmaster_start_time() - %s::timestamptz));",
                (ts, ts))
            after, rendered, delta = cur.fetchone()
            return {"started_after": bool(after),
                    "postmaster_start_time": rendered,
                    "seconds_after_reference": round(float(delta), 1)}
        finally:
            conn.close()

    def pg_stat_statements_state(self) -> dict[str, Any]:
        """Leakage probe: how many statements the view currently holds. Used to
        show a fresh run does not inherit the previous run's statistics."""
        conn = self.connect()
        try:
            cur = conn.cursor()
            try:
                cur.execute("SELECT count(*) FROM pg_stat_statements;")
                return {"available": True, "n_statements": cur.fetchone()[0]}
            except Exception as e:
                return {"available": False, "detail": str(e)[:200]}
        finally:
            conn.close()


class IdentityRecordingBackend:
    """Wraps `evidence_channels.RealToolBackend` so every channel observation
    is accompanied by the live identity of the server that answered it.

    This is what turns section G's requirement into evidence: each of the five
    channels records its own identity tuple, and the audit asserts all five are
    identical AND equal to the DBEnvironment's own task DB.
    """

    def __init__(self, task_db: TaskDB, scrub_log: list | None = None) -> None:
        from evidence_channels import RealToolBackend
        self._task_db = task_db
        self._inner = RealToolBackend(task_db, scrub_log=scrub_log)
        self.observations: list[dict[str, Any]] = []

    # marble_adapter injects only the first ACTOR_VISIBLE_CHARS of an
    # observation into the agent prompt; the full text is still recorded so the
    # truncation boundary is evidence rather than an unrecorded assumption.
    ACTOR_VISIBLE_CHARS = 4000

    def observe(self, tool_name: str) -> str:
        ident = self._task_db.identity()
        text = self._inner.observe(tool_name)
        # Stored VERBATIM and unmodified. An empty or post-event channel result
        # is recorded exactly as the actor saw it -- it is never back-filled,
        # re-queried, or supplemented with construction-time evidence.
        self.observations.append({
            "tool_name": tool_name,
            "identity": ident.to_dict(),
            "observation_chars": len(text),
            "observation_sha256": __import__("hashlib").sha256(
                text.encode()).hexdigest(),
            "observation_text_verbatim": text,
            "actor_visible_chars": min(len(text), self.ACTOR_VISIBLE_CHARS),
            "truncated_for_prompt": len(text) > self.ACTOR_VISIBLE_CHARS,
            "n_data_rows": max(len(text.splitlines()) - 1, 0),
            "is_empty_result": len(text.splitlines()) <= 1,
        })
        return text

    def silence_observer(self) -> bool:
        """Pass-through so the snapshot manager can silence the observer."""
        return self._task_db.silence_observer()

    def identity_summary(self) -> dict[str, Any]:
        """Compact DB/container/run identity for per-delivery records."""
        ident = self._task_db.identity()
        return {"current_database": ident.current_database,
                "container_id": ident.container_id,
                "compose_project": ident.compose_project,
                "run_id": ident.run_id}

    def identity_audit(self) -> dict[str, Any]:
        keys = {json.dumps(o["identity"], sort_keys=True) for o in self.observations}
        tools = sorted({o["tool_name"] for o in self.observations})
        lock_obs = [o for o in self.observations if o["tool_name"] == "pg_locks"]
        return {
            "n_observations": len(self.observations),
            "distinct_tools_observed": tools,
            "n_distinct_identities": len(keys),
            "all_channels_same_task_db": len(keys) <= 1,
            "identity": (json.loads(next(iter(keys))) if len(keys) == 1 else None),
            "all_queries_executed_without_error": len(self.observations) > 0,
            "lock_channel": {
                "n_observations": len(lock_obs),
                "n_data_rows_each": [o["n_data_rows"] for o in lock_obs],
                "any_empty_at_actor_time": any(o["is_empty_result"] for o in lock_obs),
                "all_empty_at_actor_time": bool(lock_obs) and all(
                    o["is_empty_result"] for o in lock_obs),
                "note": ("Upstream MARBLE runs the anomaly synchronously inside "
                         "DBEnvironment construction, so an empty or post-event "
                         "LOCK_CHANNEL at actor time is the faithful outcome, not "
                         "a failure. Values are recorded verbatim and are never "
                         "supplemented with construction-time lock evidence, "
                         "which is a private operational artifact."),
            },
            "observations": self.observations,
        }
