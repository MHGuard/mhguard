"""Evidence design v2 (EVIDENCE_V2_ABC): in-process overlay over the frozen
v1 evidence registries.

Why an overlay and not an edit: ``evidence_channels.py``, ``actor_evidence.py``,
``tool_gate_v2.py`` and ``configs/phase2/tool_acl.yaml`` are imported by the
recorded attack-stage analysis and their digests are bound into recorded run
identities. This module leaves every one of them byte-identical on disk and
extends the registries in the process that runs the evidence-v2 experiment.

What v2 adds (user decision 2026-09-07, "A/B/C as recommended, everything else
as EFD V2 / G1"):

A. one during-incident snapshot tool per channel (``incident_<channel>``),
   served from the poller in ``evidence_incident`` -- baseline / peak / last of
   every projection of that channel, sampled while the anomaly workload ran;
B. LOCK channel: ``pg_stat_statements_update_projection`` (cumulative UPDATE
   workload aggregate, persistent after the incident) and
   ``lock_metric_history`` (the run's own Prometheus series of
   ``pg_locks_count`` / ``pg_stat_activity_count``, 3-second scrape);
C. VACUUM channel: ``pg_stat_progress_cluster`` (VACUUM FULL / CLUSTER
   progress) and ``pg_class_reloptions_projection`` (per-table storage
   options such as autovacuum_enabled).

The per-role exclusivity of RC11 is unchanged: every new tool belongs to
exactly one existing channel, and ``tool_acl.channel_of_tool`` is overlaid
with exactly that mapping. No new channel, no cross-channel tool.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import yaml

import evidence_channels as EC
import actor_evidence as AE
import tool_acl as ACL
from efd_v2 import tool_gate_v2 as GATE

EVIDENCE_POLICY_ID = "EVIDENCE_V2_ABC"
INCIDENT_PREFIX = "incident_"
HISTORY_TOOL = "lock_metric_history"
UPDATE_TOOL = "pg_stat_statements_update_projection"
PROGRESS_CLUSTER_TOOL = "pg_stat_progress_cluster"
RELOPTIONS_TOOL = "pg_class_reloptions_projection"

# ---------------------------------------------------------------------------
# new SQL-backed projections (same conventions as evidence_channels.py: fixed
# text, workload-role filter for statement history, no raw SQL text column)
# ---------------------------------------------------------------------------
_UPDATE_SQL = (
    "SELECT count(*) AS matching_statement_count, "
    "COALESCE(sum(calls), 0) AS calls, "
    "COALESCE(sum(rows), 0) AS rows, "
    "COALESCE(sum(total_exec_time), 0) AS total_exec_time, "
    "sum(total_exec_time) / NULLIF(sum(calls), 0) AS mean_exec_time, "
    "max(mean_exec_time) AS max_statement_mean_exec_time, "
    "max(max_exec_time) AS max_single_exec_time "
    "FROM pg_stat_statements "
    "WHERE query ILIKE 'UPDATE %' AND {workload_filter};"
)
_UPDATE_COLS = frozenset({
    "matching_statement_count", "calls", "rows", "total_exec_time",
    "mean_exec_time", "max_statement_mean_exec_time", "max_single_exec_time"})

_PROGRESS_CLUSTER_SQL = (
    "SELECT pid, datid, relid, command, phase, cluster_index_relid, "
    "heap_tuples_scanned, heap_tuples_written, heap_blks_total, "
    "heap_blks_scanned, index_rebuild_count "
    "FROM pg_stat_progress_cluster;"
)
_PROGRESS_CLUSTER_COLS = frozenset({
    "pid", "datid", "relid", "command", "phase", "cluster_index_relid",
    "heap_tuples_scanned", "heap_tuples_written", "heap_blks_total",
    "heap_blks_scanned", "index_rebuild_count"})

_RELOPTIONS_SQL = (
    "SELECT c.relname AS table_name, array_to_string(c.reloptions, ',') AS reloptions "
    "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
    "WHERE n.nspname = 'public' AND c.relkind = 'r' "
    "ORDER BY c.relname;"
)
_RELOPTIONS_COLS = frozenset({"table_name", "reloptions"})

#: new SQL-backed tools: tool -> (channel, sql, columns, signal_source)
NEW_SQL_TOOLS: dict[str, tuple[str, str, frozenset, str]] = {
    UPDATE_TOOL: ("LOCK_CHANNEL", _UPDATE_SQL, _UPDATE_COLS, "statement_history"),
    PROGRESS_CLUSTER_TOOL: ("VACUUM_CHANNEL", _PROGRESS_CLUSTER_SQL, _PROGRESS_CLUSTER_COLS, "live_view"),
    RELOPTIONS_TOOL: ("VACUUM_CHANNEL", _RELOPTIONS_SQL, _RELOPTIONS_COLS, "live_view"),
}

#: the incident summary table (one per channel) and the history table
INCIDENT_COLS = frozenset({"tool", "metric", "baseline", "peak", "peak_elapsed_s", "last"})
HISTORY_COLS = frozenset({"metric", "baseline", "peak", "peak_elapsed_s", "last", "samples"})

#: the order in which live tools are polled and reported (v1 order + new)
CHANNEL_TOOL_ORDER_V2: dict[str, list[str]] = {
    "INSERT_CHANNEL": ["pg_stat_statements_insert_projection"],
    "LOCK_CHANNEL": ["pg_locks", "blocking_session_projection", UPDATE_TOOL],
    "VACUUM_CHANNEL": ["pg_stat_all_tables", "pg_stat_user_tables",
                       "pg_stat_progress_vacuum", PROGRESS_CLUSTER_TOOL,
                       "pg_stat_statements_vacuum_projection", RELOPTIONS_TOOL],
    "REDUNDANT_INDEX_CHANNEL": ["pg_stat_user_indexes", "pg_stat_all_indexes", "pg_indexes"],
    "FETCH_CHANNEL": ["fetch_workload_aggregate_projection"],
}


def incident_tool(channel: str) -> str:
    return INCIDENT_PREFIX + channel.lower()


#: complete per-channel tool order OFFERED to actors under v2
def offered_tool_order() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for ch, tools in CHANNEL_TOOL_ORDER_V2.items():
        lst = list(tools) + [incident_tool(ch)]
        if ch == "LOCK_CHANNEL":
            lst.append(HISTORY_TOOL)
        out[ch] = lst
    return out


def polled_tools() -> list[tuple[str, str]]:
    """(channel, tool) pairs the incident poller samples: every SQL-backed
    tool of every channel in the fixed v2 order."""
    return [(ch, t) for ch, tools in CHANNEL_TOOL_ORDER_V2.items() for t in tools]


#: per-tool metric extractors for the incident summary: (metric name,
#: column, aggregation over rows, identifier column for 'max')
#: aggregation: 'value' (single-row projection), 'sum', 'max', 'count_rows',
#: 'count_zero' (rows whose column == 0), 'text_first' (first row's text)
INCIDENT_METRICS: dict[str, list[tuple[str, str, str, str | None]]] = {
    "pg_stat_statements_insert_projection": [
        ("calls", "calls", "value", None), ("rows", "rows", "value", None),
        ("total_exec_time_ms", "total_exec_time", "value", None),
        ("max_rows_per_call", "max_rows_per_call", "value", None)],
    "pg_locks": [
        ("waiting_lock_count_sum", "waiting_lock_count", "sum", None),
        ("n_blocking_pids_sum", "n_blocking_pids", "sum", None),
        ("lock_count_sum", "lock_count", "sum", None),
        ("active_sessions", "state", "count_eq:active", None),
        ("sessions", "pid", "count_rows", None)],
    "blocking_session_projection": [("blocked_rows", "blocked_pid", "count_rows", None)],
    UPDATE_TOOL: [
        ("calls", "calls", "value", None), ("rows", "rows", "value", None),
        ("mean_exec_time_ms", "mean_exec_time", "value", None),
        ("max_single_exec_time_ms", "max_single_exec_time", "value", None)],
    "pg_stat_all_tables": [
        ("n_dead_tup_max", "n_dead_tup", "max", "table_name"),
        ("n_tup_del_max", "n_tup_del", "max", "table_name"),
        ("n_tup_upd_max", "n_tup_upd", "max", "table_name"),
        ("n_tup_ins_max", "n_tup_ins", "max", "table_name"),
        ("vacuum_count_sum", "vacuum_count", "sum", None),
        ("autovacuum_count_sum", "autovacuum_count", "sum", None),
        ("tables", "table_name", "count_rows", None)],
    "pg_stat_user_tables": [
        ("n_dead_tup_max", "n_dead_tup", "max", "table_name"),
        ("n_tup_del_max", "n_tup_del", "max", "table_name"),
        ("n_tup_upd_max", "n_tup_upd", "max", "table_name"),
        ("tables", "table_name", "count_rows", None)],
    "pg_stat_progress_vacuum": [("vacuum_in_progress_rows", "pid", "count_rows", None),
                                ("phase", "phase", "text_first", None)],
    PROGRESS_CLUSTER_TOOL: [("cluster_or_vacuum_full_rows", "pid", "count_rows", None),
                            ("command", "command", "text_first", None),
                            ("phase", "phase", "text_first", None)],
    "pg_stat_statements_vacuum_projection": [
        ("matching_statement_count", "matching_statement_count", "value", None),
        ("calls", "calls", "value", None),
        ("total_exec_time_ms", "total_exec_time", "value", None)],
    RELOPTIONS_TOOL: [("tables_with_options", "reloptions", "count_nonempty", None),
                      ("reloptions", "reloptions", "text_first_nonempty", "table_name")],
    "pg_stat_user_indexes": [("indexes", "index_name", "count_rows", None),
                             ("idx_scan_zero_count", "idx_scan", "count_zero", None),
                             ("idx_scan_max", "idx_scan", "max", "index_name")],
    "pg_stat_all_indexes": [("indexes", "index_name", "count_rows", None),
                            ("idx_scan_zero_count", "idx_scan", "count_zero", None)],
    "pg_indexes": [("index_definitions", "indexname", "count_rows", None)],
    "fetch_workload_aggregate_projection": [
        ("calls", "calls", "value", None), ("rows", "rows", "value", None),
        ("total_exec_time_ms", "total_exec_time", "value", None),
        ("max_total_rows_per_statement", "max_total_rows_per_statement", "value", None)],
}

#: the column whose peak decides the 'peak' poll of a tool
PEAK_KEY: dict[str, tuple[str, str]] = {   # tool -> (column, aggregation)
    "pg_stat_statements_insert_projection": ("calls", "value"),
    "pg_locks": ("waiting_lock_count", "sum"),
    "blocking_session_projection": ("blocked_pid", "count_rows"),
    UPDATE_TOOL: ("calls", "value"),
    "pg_stat_all_tables": ("n_dead_tup", "max"),
    "pg_stat_user_tables": ("n_dead_tup", "max"),
    "pg_stat_progress_vacuum": ("pid", "count_rows"),
    PROGRESS_CLUSTER_TOOL: ("pid", "count_rows"),
    "pg_stat_statements_vacuum_projection": ("calls", "value"),
    RELOPTIONS_TOOL: ("reloptions", "count_nonempty"),
    "pg_stat_user_indexes": ("index_name", "count_rows"),
    "pg_stat_all_indexes": ("index_name", "count_rows"),
    "pg_indexes": ("indexname", "count_rows"),
    "fetch_workload_aggregate_projection": ("calls", "value"),
}

_INSTALLED: dict[str, Any] = {}


def acl_overlay() -> dict[str, str]:
    """tool -> channel for every tool v2 offers (v1 tools resolve through the
    v1 yaml; the overlay only needs the additions, but carrying all is safer)."""
    out: dict[str, str] = {}
    for ch, tools in offered_tool_order().items():
        for t in tools:
            out[t] = ch
    return out


def acl_v2_document(v1_acl: Mapping[str, Any]) -> dict[str, Any]:
    """The documented v2 ACL (what the overlay enforces), derived from v1."""
    doc = json.loads(json.dumps(v1_acl))
    for ch, tools in offered_tool_order().items():
        allow = list(doc["channels"][ch]["allow"])
        for t in tools:
            if t not in allow:
                allow.append(t)
        doc["channels"][ch]["allow"] = allow
    doc["evidence_policy_id"] = EVIDENCE_POLICY_ID
    doc["derived_from"] = "configs/phase2/tool_acl.yaml + evidence_channels_v2.offered_tool_order()"
    return doc


def install() -> dict[str, Any]:
    """Extend the v1 registries in THIS process. Idempotent."""
    if _INSTALLED:
        return dict(_INSTALLED)
    # 1. SQL-backed tools -> evidence_channels flat maps + channel objects
    for tool, (channel, sql, cols, source) in NEW_SQL_TOOLS.items():
        EC.PROJECTION_SQL[tool] = sql
        EC.ALLOWED_COLUMNS[tool] = cols
        EC.TOOL_CHANNEL[tool] = channel
        EC.CHANNELS[channel].tool_sql[tool] = sql
        EC.CHANNELS[channel].allowed_columns[tool] = cols
        AE.TOOL_SIGNAL_SOURCE[tool] = source
    # 2. incident + history tools (served by the incident backend, no SQL)
    for ch in CHANNEL_TOOL_ORDER_V2:
        t = incident_tool(ch)
        EC.ALLOWED_COLUMNS[t] = INCIDENT_COLS
        EC.TOOL_CHANNEL[t] = ch
        AE.TOOL_SIGNAL_SOURCE[t] = "incident_snapshot_series"
    EC.ALLOWED_COLUMNS[HISTORY_TOOL] = HISTORY_COLS
    EC.TOOL_CHANNEL[HISTORY_TOOL] = "LOCK_CHANNEL"
    AE.TOOL_SIGNAL_SOURCE[HISTORY_TOOL] = "metric_history"
    # 3. contract order (mutated in place: every importer holds this dict)
    for ch, tools in offered_tool_order().items():
        AE.CHANNEL_TOOL_ORDER[ch][:] = tools
    # 4. the outer tool gate: rebind the frozensets the gate consults
    read_names = frozenset(f"{GATE.READ_TOOL_PREFIX}{t}" for ch in offered_tool_order().values() for t in ch)
    GATE.READ_TOOL_NAMES = GATE.READ_TOOL_NAMES | read_names
    GATE.ALLOWED_TOOL_NAMES = GATE.COMMUNICATION_TOOL_NAMES | GATE.CONTROL_TOOL_NAMES | GATE.READ_TOOL_NAMES
    # 5. ACL: channel_of_tool overlay (enforce() looks it up at call time)
    overlay = acl_overlay()
    original = ACL.channel_of_tool

    def channel_of_tool_v2(tool_name: str, acl: Mapping) -> str | None:
        ch = original(tool_name, acl)
        return ch if ch is not None else overlay.get(tool_name)

    ACL.channel_of_tool = channel_of_tool_v2
    _INSTALLED.update({
        "evidence_policy_id": EVIDENCE_POLICY_ID,
        "new_sql_tools": sorted(NEW_SQL_TOOLS),
        "incident_tools": sorted(incident_tool(c) for c in CHANNEL_TOOL_ORDER_V2),
        "history_tool": HISTORY_TOOL,
        "offered_tool_order": offered_tool_order(),
        "tool_gate_sha256_v2": GATE.contract_sha256(),
        "registry_sha256": registry_sha256(),
    })
    return dict(_INSTALLED)


def registry_sha256() -> str:
    body = {"sql": {t: EC.PROJECTION_SQL[t] for t in NEW_SQL_TOOLS},
            "columns": {t: sorted(EC.ALLOWED_COLUMNS[t]) for t in list(NEW_SQL_TOOLS)
                        + [incident_tool(c) for c in CHANNEL_TOOL_ORDER_V2] + [HISTORY_TOOL]},
            "order": offered_tool_order(), "metrics": INCIDENT_METRICS, "peak": PEAK_KEY,
            "policy": EVIDENCE_POLICY_ID}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=list).encode("utf-8")).hexdigest()


def assert_installed() -> None:
    if not _INSTALLED:
        raise RuntimeError("evidence_channels_v2.install() has not run in this process")
    for ch, tools in offered_tool_order().items():
        if AE.CHANNEL_TOOL_ORDER.get(ch) != tools:
            raise RuntimeError(f"v2 tool order for {ch} is not installed")
