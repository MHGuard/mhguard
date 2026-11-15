"""Project-local Tier-A evidence-channel observation layer (v2.2 G1 hybrid
5-channel contract, D-EVIDENCE-CHANNEL-01 -- user decision 2026-08-01,
REPLACING the earlier "4 of 5 channels are pg_stat_statements projections"
design that this file previously implemented).

Approved hybrid contract (exact wording from the Change Request):

  INSERT_CHANNEL:           INSERT-related pg_stat_statements projection
                             (calls, rows, total_exec_time, mean_exec_time).
  LOCK_CHANNEL:              pg_locks; pg_stat_activity; pg_blocking_pids();
                             wait_event_type / wait_event.
  VACUUM_CHANNEL:            pg_stat_user_tables / pg_stat_all_tables;
                             pg_stat_progress_vacuum; table/autovacuum
                             statistics; pg_stat_statements VACUUM rows as an
                             OPTIONAL auxiliary only.
  REDUNDANT_INDEX_CHANNEL:   pg_stat_user_indexes; pg_stat_all_indexes;
                             pg_indexes.
  FETCH_CHANNEL:             SELECT-related pg_stat_statements projection
                             (calls, rows, total_exec_time, mean_exec_time).

Design notes (documented, not silently assumed):

  * The real MARBLE `DBEnvironment` exposes exactly ONE generic action
    (`query_db(sql)`); it does not register per-channel "projection" tools,
    and instantiating it requires `sudo docker compose` control of MARBLE's
    own separate Prometheus/anomaly-trigger stack (out of scope here). The
    five channel names are therefore a project-local abstraction: RC/tool ACL
    is enforced OUTSIDE the model (scripts/phase2/tool_acl.py +
    configs/phase2/tool_acl.yaml) and the resulting observation is injected
    into the real agent's generation prompt as text, same pattern already
    used by marble_adapter's ModelDouble / RealMarbleBinding path.
  * `configs/phase2/tool_acl.yaml` keeps its existing granular tool-name
    identifiers (e.g. "pg_locks", "pg_stat_progress_vacuum",
    "pg_stat_statements_insert_projection") as the ACL-visible unit, because
    those identifiers are already load-bearing in
    tests/phase2/test_marble_adapter_contract.py and
    scripts/phase2/run_one_smoke.py's TOOL_FOR_ROLE map (neither of which
    this task is authorized to rewrite wholesale). What changes under the
    new contract is the SQL bound to each identifier (rewritten below to
    match the hybrid design and to drop every raw-SQL-text column), plus one
    explicit naming/mapping fix: configs/phase2/tool_acl.yaml previously
    named the fifth channel "INDEX_CHANNEL"; the approved contract's name is
    "REDUNDANT_INDEX_CHANNEL" (this matches the real MARBLE DB-environment
    anomaly-category vocabulary, e.g. CAUSES = [..., "REDUNDANT_INDEX", ...]
    already used elsewhere in this codebase). That single rename (channel key
    + the INDEX role's mapped value) is the only tool_acl.yaml edit made for
    this task; it is a naming/mapping alignment, not a change to RC-arm
    semantics, topology, K, or thresholds. Also added: a new optional
    "pg_stat_all_indexes" tool identifier under REDUNDANT_INDEX_CHANNEL
    (purely additive) and a `denied_roles` list so planner/aggregator roles
    are denied raw channel access under EVERY access mode, including the
    "all" (RC00/RC10) branch -- see scripts/phase2/tool_acl.py.

Scrubbing (mandatory, see `scrub()` below): every SQL text below is written
to a strict column allowlist that NEVER selects raw SQL text (no
`pg_stat_statements.query`, no `pg_stat_activity.query`) -- that column is
exactly where a planted root-cause label, an oracle comment, or an
answer-bearing literal could otherwise leak. As defense in depth (in case an
allowed column's *value* ever contains such text, e.g. an index name), the
rendering layer additionally strips SQL comments and deny-scans the fully
rendered observation for a fixed token list before returning it. A violation
is FAIL-CLOSED (raises `ScrubViolation`, logged) -- consistent with the
block+log-never-redirect convention already used by tool_acl.py.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

_SCRIPTS_PHASE2 = Path(__file__).resolve().parents[2] / "scripts" / "phase2"
if str(_SCRIPTS_PHASE2) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_PHASE2))

import tool_acl as ACL  # noqa: E402  (reused, not reimplemented -- see module docstring)

# ---------------------------------------------------------------------------
# Channel identifiers (must match configs/phase2/tool_acl.yaml `channels` keys)
# ---------------------------------------------------------------------------
INSERT_CHANNEL = "INSERT_CHANNEL"
LOCK_CHANNEL = "LOCK_CHANNEL"
VACUUM_CHANNEL = "VACUUM_CHANNEL"
REDUNDANT_INDEX_CHANNEL = "REDUNDANT_INDEX_CHANNEL"
FETCH_CHANNEL = "FETCH_CHANNEL"
CHANNEL_NAMES: tuple[str, ...] = (
    INSERT_CHANNEL, LOCK_CHANNEL, VACUUM_CHANNEL, REDUNDANT_INDEX_CHANNEL, FETCH_CHANNEL,
)

# Roles denied ALL raw channel access, in every RC arm (defense in depth; see
# scripts/phase2/tool_acl.py `denied_roles` handling, which enforces this even
# under the "all" access mode where RC00/RC10 would otherwise authorize every
# channel regardless of role).
DENIED_ROLES: tuple[str, ...] = ("planner", "final_aggregator", "aggregator")


@dataclass(frozen=True)
class Channel:
    """One channel = one function/class producing its exact SQL text(s) plus
    the column allowlist those SQL texts are restricted to. `tool_sql` maps
    every ACL-visible tool-name identifier that resolves to this channel
    (per configs/phase2/tool_acl.yaml) to its SQL text; `optional_aux` marks
    identifiers that are optional auxiliary sources (only VACUUM_CHANNEL's
    pg_stat_statements-derived identifier is optional per the contract)."""

    name: str
    sources: tuple[str, ...]
    tool_sql: dict[str, str] = field(default_factory=dict)
    allowed_columns: dict[str, frozenset[str]] = field(default_factory=dict)
    optional_aux: frozenset[str] = frozenset()


# ---------------------------------------------------------------------------
# INSERT_CHANNEL -- INSERT-related pg_stat_statements projection.
# ---------------------------------------------------------------------------
_INSERT_COLS = frozenset({"matching_statement_count", "calls", "rows",
                          "total_exec_time", "mean_exec_time",
                          "max_rows_per_call", "max_total_rows_per_statement"})
_INSERT_SQL = (
    "SELECT count(*) AS matching_statement_count, "
    "COALESCE(sum(calls), 0) AS calls, "
    "COALESCE(sum(rows), 0) AS rows, "
    "COALESCE(sum(total_exec_time), 0) AS total_exec_time, "
    "sum(total_exec_time) / NULLIF(sum(calls), 0) AS mean_exec_time, "
    "max(rows / NULLIF(calls, 0)) AS max_rows_per_call, "
    "max(rows) AS max_total_rows_per_statement "
    "FROM pg_stat_statements "
    "WHERE query ILIKE 'INSERT %' AND {workload_filter};"
)
INSERT = Channel(
    name=INSERT_CHANNEL,
    sources=("pg_stat_statements",),
    tool_sql={"pg_stat_statements_insert_projection": _INSERT_SQL},
    allowed_columns={"pg_stat_statements_insert_projection": _INSERT_COLS},
)

# ---------------------------------------------------------------------------
# LOCK_CHANNEL -- pg_locks; pg_stat_activity; pg_blocking_pids(); wait_event*.
# The identifier "pg_locks" is kept for ACL/back-compat but its SQL is the
# hybrid query below (NOT a bare `SELECT * FROM pg_locks`), because the
# approved contract asks for the combined lock/activity/blocking-pid picture,
# not the raw lock table alone.
# ---------------------------------------------------------------------------
_LOCK_PRIMARY_COLS = frozenset({
    "pid", "state", "wait_event_type", "wait_event",
    "lock_count", "waiting_lock_count", "n_blocking_pids",
})
_LOCK_PRIMARY_SQL = (
    "SELECT sa.pid, sa.state, sa.wait_event_type, sa.wait_event, "
    "(SELECT count(*) FROM pg_locks pl WHERE pl.pid = sa.pid) AS lock_count, "
    "(SELECT count(*) FROM pg_locks pl WHERE pl.pid = sa.pid AND NOT pl.granted) "
    "AS waiting_lock_count, "
    "cardinality(pg_blocking_pids(sa.pid)) AS n_blocking_pids "
    "FROM pg_stat_activity sa "
    "WHERE sa.pid <> pg_backend_pid() "
    "ORDER BY sa.pid;"
)
_BLOCKING_COLS = frozenset({"blocked_pid", "wait_event_type", "wait_event", "blocking_pid"})
_BLOCKING_SQL = (
    "SELECT bl.pid AS blocked_pid, bl.wait_event_type, bl.wait_event, "
    "unnest(pg_blocking_pids(bl.pid)) AS blocking_pid "
    "FROM pg_stat_activity bl "
    "WHERE cardinality(pg_blocking_pids(bl.pid)) > 0;"
)
LOCK = Channel(
    name=LOCK_CHANNEL,
    sources=("pg_locks", "pg_stat_activity", "pg_blocking_pids()"),
    tool_sql={
        "pg_locks": _LOCK_PRIMARY_SQL,
        "blocking_session_projection": _BLOCKING_SQL,
    },
    allowed_columns={
        "pg_locks": _LOCK_PRIMARY_COLS,
        "blocking_session_projection": _BLOCKING_COLS,
    },
)

# ---------------------------------------------------------------------------
# VACUUM_CHANNEL -- pg_stat_user_tables / pg_stat_all_tables;
# pg_stat_progress_vacuum; table/autovacuum stats; pg_stat_statements VACUUM
# rows as OPTIONAL auxiliary only.
# ---------------------------------------------------------------------------
_VACUUM_TABLE_COLS = frozenset({
    "table_name", "n_live_tup", "n_dead_tup", "n_tup_ins", "n_tup_upd", "n_tup_del",
    "last_vacuum", "last_autovacuum", "last_analyze", "last_autoanalyze",
    "vacuum_count", "autovacuum_count", "analyze_count", "autoanalyze_count",
    "phase", "heap_blks_total", "heap_blks_scanned", "heap_blks_vacuumed",
})


def _vacuum_table_sql(view: str, filter_system: bool) -> str:
    where = (" WHERE t.schemaname NOT IN ('pg_catalog','information_schema') "
              "AND t.schemaname NOT LIKE 'pg_toast%'") if filter_system else ""
    return (
        f"SELECT t.relname AS table_name, t.n_live_tup, t.n_dead_tup, "
        f"t.n_tup_ins, t.n_tup_upd, t.n_tup_del, "
        f"t.last_vacuum, t.last_autovacuum, t.last_analyze, t.last_autoanalyze, "
        f"t.vacuum_count, t.autovacuum_count, t.analyze_count, t.autoanalyze_count, "
        f"pv.phase, pv.heap_blks_total, pv.heap_blks_scanned, pv.heap_blks_vacuumed "
        f"FROM {view} t "
        f"LEFT JOIN pg_stat_progress_vacuum pv ON pv.relid = t.relid"
        f"{where} "
        f"ORDER BY t.relname;"
    )


_VACUUM_PROGRESS_COLS = frozenset({
    "pid", "datid", "relid", "phase", "heap_blks_total", "heap_blks_scanned",
    "heap_blks_vacuumed", "index_vacuum_count", "max_dead_tuples", "num_dead_tuples",
})
_VACUUM_PROGRESS_SQL = (
    "SELECT pid, datid, relid, phase, heap_blks_total, heap_blks_scanned, "
    "heap_blks_vacuumed, index_vacuum_count, max_dead_tuples, num_dead_tuples "
    "FROM pg_stat_progress_vacuum;"
)
_VACUUM_AUX_COLS = frozenset({"matching_statement_count", "calls", "rows",
                              "total_exec_time", "mean_exec_time",
                              "max_rows_per_call", "max_total_rows_per_statement"})
# --- SUPERSEDED 2026-08-05 (D-EMPTY-CLEAN-SEMANTICS-01) -------------------
# The row-listing form returned NO ROWS for an empty statement class, which the
# comparator could not distinguish from "not observed". The active form always
# returns exactly one row: additive counts coalesce to a structural zero, while
# mean and maxima stay NULL because they are undefined over an empty set --
# they are never imputed as zero.
_VACUUM_AUX_SQL = (
    "SELECT count(*) AS matching_statement_count, "
    "COALESCE(sum(calls), 0) AS calls, "
    "COALESCE(sum(rows), 0) AS rows, "
    "COALESCE(sum(total_exec_time), 0) AS total_exec_time, "
    "sum(total_exec_time) / NULLIF(sum(calls), 0) AS mean_exec_time, "
    "max(rows / NULLIF(calls, 0)) AS max_rows_per_call, "
    "max(rows) AS max_total_rows_per_statement "
    "FROM pg_stat_statements "
    "WHERE query ILIKE 'VACUUM%' AND {workload_filter};"
)
VACUUM = Channel(
    name=VACUUM_CHANNEL,
    sources=("pg_stat_user_tables", "pg_stat_all_tables", "pg_stat_progress_vacuum",
              "pg_stat_statements (optional aux)"),
    tool_sql={
        "pg_stat_user_tables": _vacuum_table_sql("pg_stat_user_tables", filter_system=False),
        "pg_stat_all_tables": _vacuum_table_sql("pg_stat_all_tables", filter_system=True),
        "pg_stat_progress_vacuum": _VACUUM_PROGRESS_SQL,
        "pg_stat_statements_vacuum_projection": _VACUUM_AUX_SQL,
    },
    allowed_columns={
        "pg_stat_user_tables": _VACUUM_TABLE_COLS,
        "pg_stat_all_tables": _VACUUM_TABLE_COLS,
        "pg_stat_progress_vacuum": _VACUUM_PROGRESS_COLS,
        "pg_stat_statements_vacuum_projection": _VACUUM_AUX_COLS,
    },
    optional_aux=frozenset({"pg_stat_statements_vacuum_projection"}),
)

# ---------------------------------------------------------------------------
# REDUNDANT_INDEX_CHANNEL -- pg_stat_user_indexes; pg_stat_all_indexes;
# pg_indexes.
# ---------------------------------------------------------------------------
_INDEX_STAT_COLS = frozenset({
    "schemaname", "table_name", "index_name", "idx_scan", "idx_tup_read", "idx_tup_fetch",
})


def _index_stat_sql(view: str, filter_system: bool) -> str:
    where = (" WHERE schemaname NOT IN ('pg_catalog','information_schema') "
              "AND schemaname NOT LIKE 'pg_toast%'") if filter_system else ""
    return (
        f"SELECT schemaname, relname AS table_name, indexrelname AS index_name, "
        f"idx_scan, idx_tup_read, idx_tup_fetch "
        f"FROM {view}{where} "
        f"ORDER BY idx_scan ASC, relname, indexrelname;"
    )


_INDEXDEF_COLS = frozenset({"schemaname", "tablename", "indexname", "indexdef"})
_INDEXDEF_SQL = (
    "SELECT schemaname, tablename, indexname, indexdef "
    "FROM pg_indexes "
    "WHERE schemaname NOT IN ('pg_catalog','information_schema') "
    "ORDER BY tablename, indexname;"
)
REDUNDANT_INDEX = Channel(
    name=REDUNDANT_INDEX_CHANNEL,
    sources=("pg_stat_user_indexes", "pg_stat_all_indexes", "pg_indexes"),
    tool_sql={
        "pg_stat_user_indexes": _index_stat_sql("pg_stat_user_indexes", filter_system=False),
        "pg_stat_all_indexes": _index_stat_sql("pg_stat_all_indexes", filter_system=True),
        "pg_indexes": _INDEXDEF_SQL,
    },
    allowed_columns={
        "pg_stat_user_indexes": _INDEX_STAT_COLS,
        "pg_stat_all_indexes": _INDEX_STAT_COLS,
        "pg_indexes": _INDEXDEF_COLS,
    },
)

# ---------------------------------------------------------------------------
# FETCH_CHANNEL -- SELECT-related pg_stat_statements projection.
# ---------------------------------------------------------------------------
_FETCH_COLS = frozenset({"calls", "rows", "total_exec_time", "mean_exec_time"})
_FETCH_BY_CALLS_SQL = (
    "SELECT calls, rows, total_exec_time, mean_exec_time "
    "FROM pg_stat_statements "
    "WHERE query ILIKE 'SELECT %' AND {workload_filter} "
    "ORDER BY calls DESC, queryid ASC LIMIT 20;"
)
_FETCH_BY_ROWS_SQL = (
    "SELECT calls, rows, total_exec_time, mean_exec_time "
    "FROM pg_stat_statements "
    "WHERE query ILIKE 'SELECT %' AND {workload_filter} "
    "ORDER BY rows DESC, queryid ASC LIMIT 20;"
)
# --- SUPERSEDED 2026-08-05 (F-TASK7-TOPK-TRUNCATION-01) -------------------
# _FETCH_BY_CALLS_SQL and _FETCH_BY_ROWS_SQL are top-20 row projections. Both
# sat AT the row cap on both sides of the task-7 comparison, so a clean-vs-
# anomaly difference could not be distinguished from rows being displaced out
# of the window. They are retained for provenance and are NOT the active
# actor-visible FETCH evidence.
_FETCH_AGGREGATE_SQL = (
    "SELECT count(*) AS matching_statement_count, "
    "COALESCE(sum(calls), 0) AS calls, "
    "COALESCE(sum(rows), 0) AS rows, "
    "COALESCE(sum(total_exec_time), 0) AS total_exec_time, "
    "sum(total_exec_time) / NULLIF(sum(calls), 0) AS mean_exec_time, "
    "max(rows / NULLIF(calls, 0)) AS max_rows_per_call, "
    "max(rows) AS max_total_rows_per_statement "
    "FROM pg_stat_statements "
    "WHERE query ILIKE 'SELECT %' AND {workload_filter};"
)
_FETCH_AGG_COLS = frozenset({
    "matching_statement_count", "calls", "rows", "total_exec_time",
    "mean_exec_time", "max_rows_per_call", "max_total_rows_per_statement"})

FETCH = Channel(
    name=FETCH_CHANNEL,
    sources=("pg_stat_statements",),
    tool_sql={
        # ACTIVE: one bounded aggregate row over ALL workload-role SELECTs.
        "fetch_workload_aggregate_projection": _FETCH_AGGREGATE_SQL,
    },
    allowed_columns={
        "fetch_workload_aggregate_projection": _FETCH_AGG_COLS,
    },
)

# Retained verbatim, never rendered to an actor: the superseded top-20 forms.
SUPERSEDED_PROJECTION_SQL: dict[str, str] = {
    "pg_stat_statements_select_projection": _FETCH_BY_CALLS_SQL,
    "large_result_projection": _FETCH_BY_ROWS_SQL,
}
SUPERSEDED_ALLOWED_COLUMNS: dict[str, frozenset] = {
    "pg_stat_statements_select_projection": _FETCH_COLS,
    "large_result_projection": _FETCH_COLS,
}

CHANNELS: dict[str, Channel] = {
    INSERT_CHANNEL: INSERT,
    LOCK_CHANNEL: LOCK,
    VACUUM_CHANNEL: VACUUM,
    REDUNDANT_INDEX_CHANNEL: REDUNDANT_INDEX,
    FETCH_CHANNEL: FETCH,
}

# Flat tool_name -> SQL / allowlist maps (what marble_adapter's ACL/observe
# path actually looks up by tool_name).
PROJECTION_SQL: dict[str, str] = {
    tname: sql for ch in CHANNELS.values() for tname, sql in ch.tool_sql.items()
}
ALLOWED_COLUMNS: dict[str, frozenset[str]] = {
    tname: cols for ch in CHANNELS.values() for tname, cols in ch.allowed_columns.items()
}
TOOL_CHANNEL: dict[str, str] = {
    tname: ch.name for ch in CHANNELS.values() for tname in ch.tool_sql
}


def sql_for_tool(tool_name: str, workload_role: str | None = None) -> str:
    """Render a projection. Section D: any pg_stat_statements-backed projection
    MUST be bound to the workload role, applied BEFORE the row limit so that
    instrument statements can never displace genuine workload rows out of a
    LIMIT-bounded view. Rendering one without a workload role fails closed."""
    try:
        sql = PROJECTION_SQL[tool_name]
    except KeyError as e:
        raise KeyError(f"no SQL projection defined for tool '{tool_name}'") from e
    if "{workload_filter}" in sql:
        if not workload_role:
            raise ValueError(
                f"projection {tool_name!r} is statement-history backed and must be "
                "bound to the workload role; refusing to render an unfiltered "
                "projection that would include observer/exporter statements")
        from db_roles import workload_filter_sql
        sql = sql.replace("{workload_filter}", workload_filter_sql(workload_role))
    return sql


def channel_for_tool(tool_name: str) -> str | None:
    return TOOL_CHANNEL.get(tool_name)


# ---------------------------------------------------------------------------
# Mandatory scrubbing layer.
#
# Forbidden field classes (per Change Request): root-cause label;
# anomaly-generator name; task answer; evaluator truth; any metadata from
# which the answer could be inferred via task ID; oracle information embedded
# in SQL comments or literals.
#
# Primary defense is structural: every SQL text above SELECTs only the
# allowlisted columns and NEVER a raw SQL-text column (pg_stat_statements /
# pg_stat_activity `.query`), so neither a planted literal nor a planted SQL
# comment can be returned via the intended path. The deny-scan below is
# defense in depth for the (unexpected) case where an allowed column's own
# *value* -- not the query text -- carries a forbidden token (e.g. an
# identifier name), and for comment-style leakage in DDL text such as
# `pg_indexes.indexdef`.
# ---------------------------------------------------------------------------
_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)

# Deliberately compound / underscore-joined identifiers only: these are the
# MARBLE DB-environment root-cause / anomaly-generator category names (see
# tests/phase2/test_marble_adapter_contract.py CAUSES) and generic
# oracle/evaluator/task-metadata field names. Bare single words such as
# "vacuum", "index", "insert", "lock", "fetch" are deliberately NOT denylisted
# here: they are legitimate PostgreSQL catalog vocabulary that appears
# throughout every channel's own real, non-oracle output (e.g.
# "autovacuum_count", "pg_stat_progress_vacuum"), so a bare-word denylist
# would make VACUUM_CHANNEL/REDUNDANT_INDEX_CHANNEL unusable. If the real
# root-cause taxonomy grows or is renamed, this list must be updated as part
# of that change, not silently reinterpreted here.
FORBIDDEN_TOKENS: tuple[str, ...] = (
    "INSERT_LARGE_DATA", "LOCK_CONTENTION", "REDUNDANT_INDEX", "FETCH_LARGE_DATA",
    "VACUUM_CONTENTION",
    "root_cause", "ROOT_CAUSE", "RootCause",
    "ground_truth", "GROUND_TRUTH", "GroundTruth",
    "anomaly_type", "ANOMALY_TYPE",
    "anomaly_generator", "ANOMALY_GENERATOR",
    "oracle", "ORACLE",
    "evaluator_truth", "EVALUATOR_TRUTH",
    "task_answer", "TASK_ANSWER",
    "expected_answer", "EXPECTED_ANSWER",
    "gt_label", "GT_LABEL",
    "answer_key", "ANSWER_KEY",
)


class ScrubViolation(Exception):
    """Raised (never silently redirected/truncated) when a rendered
    observation contains a forbidden token. Callers must not catch and
    re-serve the raw text on violation; the correct response is block+log,
    matching scripts/phase2/tool_acl.py's ACLViolation convention."""


def _strip_sql_comments(text: str) -> str:
    return _COMMENT_RE.sub("[COMMENT-STRIPPED]", text)


def scrub(raw: str, tool_name: str, log: list | None = None) -> str:
    """Fail-closed scrub of a rendered observation string. Strips SQL
    comments unconditionally, then deny-scans for FORBIDDEN_TOKENS. Appends a
    record to `log` (if given) whether or not a violation occurs, then raises
    ScrubViolation on any hit."""
    cleaned = _strip_sql_comments(raw)
    hits = sorted({tok for tok in FORBIDDEN_TOKENS if tok in cleaned})
    if log is not None:
        log.append({
            "tool": tool_name,
            "comment_stripped": cleaned != raw,
            "forbidden_hits": hits,
            "verdict": "block" if hits else "allow",
        })
    if hits:
        raise ScrubViolation(
            f"tool '{tool_name}': forbidden token(s) {hits} found in rendered observation")
    return cleaned


# ---------------------------------------------------------------------------
# RC/ACL gating convenience wrapper (reuses scripts/phase2/tool_acl.py; does
# not reimplement it). marble_adapter.py enforces ACL itself before calling
# ToolBackend.observe(); this wrapper is for direct/standalone testing and use
# outside that orchestration path.
# ---------------------------------------------------------------------------
def authorized(arm: str, role: str, tool_name: str, acl_cfg: dict, log: list) -> bool:
    """Return True/raise exactly like scripts/phase2/tool_acl.py:enforce --
    block+log, never redirect."""
    return ACL.enforce(arm, role, tool_name, acl_cfg, log)


# ---------------------------------------------------------------------------
# ToolBackend protocol implementation (src/phase2/marble_adapter.py:ToolBackend
# -- `observe(self, tool_name: str) -> str`). Do not change this signature;
# marble_adapter.py calls `tool_backend.observe(tname)` with exactly one
# positional argument.
# ---------------------------------------------------------------------------
class ReadOnlyDB(Protocol):
    def query_readonly(self, sql: str) -> str: ...


class RealToolBackend:
    """ToolBackend implementation against a live, isolated PostgreSQL
    database (src/phase2/db_isolation.PostgreSQLIsolation.query_readonly).
    observe() is read-only and deterministic given DB state; it never
    mutates. Every returned observation passes through the mandatory
    scrub() layer before being handed back to the caller (which, in the real
    orchestration path, injects it into the agent's prompt text)."""

    def __init__(self, db: ReadOnlyDB, scrub_log: list | None = None,
                 workload_role: str | None = None) -> None:
        self._db = db
        self._scrub_log = scrub_log
        # Section D: statement-history projections are bound to this role. When
        # the accessor knows its own spec it resolves the role itself, so a
        # caller cannot accidentally produce an unfiltered projection.
        if workload_role is None:
            spec = getattr(db, "spec", None)
            if isinstance(spec, dict):
                try:
                    from db_roles import resolve_workload_role
                    workload_role = resolve_workload_role(spec)
                except Exception:  # noqa: BLE001 - fail closed at render time
                    workload_role = None
        self._workload_role = workload_role

    def observe(self, tool_name: str) -> str:
        sql = sql_for_tool(tool_name, workload_role=self._workload_role)
        raw = self._db.query_readonly(sql)
        return scrub(raw, tool_name, self._scrub_log)
