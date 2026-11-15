"""EV2R-DESC1: per-tool descriptions, role-profile tool lists and observation
semantics for the EVIDENCE_V2_ABC tool set (user decision 2026-09-09).

This module changes DESCRIPTIONS and METADATA only. Every SQL text, column
allowlist, incident metric, peak key, sampling interval and history query is
read from the frozen registries (``evidence_channels``,
``evidence_channels_v2``, ``evidence_incident``) and is not modified here.

Three consumers, one source of truth:

* ``function_description(projection, channel)`` -- the OpenAI function
  description the DESC1 dispatcher offers (visible from the actor's very
  first own tool selection; no extra model call or protocol step);
* ``profile_views(role, acl_cfg)`` -- the ``{AUTHORIZED_VIEWS}`` text of the
  RC11 role profile (self AND public profile: the runtime shows the same
  profile to the actor and to its neighbours), listing exactly the tools the
  dispatcher offers for that role, in the offered order;
* ``result_semantics(projection)`` / ``incident_peak_rule`` /
  ``HISTORY_*`` -- the small typed metadata the DESC1 dispatcher stamps on a
  tool result so that the runtime carries it into the tool message, the
  own-observation memory event and later memory renderings.

Descriptions state capabilities and data meaning. They never instruct an
actor to read a particular tool, to read in a particular order, or to choose
or exclude a cause (guarded by ``assert_no_behaviour_mandate``).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

import evidence_channels as EC
import evidence_channels_v2 as V2
import evidence_incident as EI
import tool_acl as ACL
from actor_evidence import TOOL_SIGNAL_SOURCE

DESCRIPTION_POLICY_ID = "EV2R_DESC1_COMPACT_DESCRIPTIONS_V2"
#: marker the DESC1 runtime clone exposes (``evidence_first.OBSERVATION_METADATA_VERSION``)
RUNTIME_METADATA_VERSION = "EV2R_DESC1_OBSERVATION_METADATA_COMPACT_V2"
#: result keys the DESC1 runtime carries into the tool message and memory
OBSERVATION_METADATA_KEYS = ("signal_source", "elapsed_reference", "semantics",
                             "peak_rule", "history_range")
RC_ARM = "RC11"

# operation classes (the vocabulary used in every description and stamp)
CURRENT = "current_snapshot"
CUMULATIVE = "cumulative_statement_aggregate"
USAGE = "cumulative_index_usage_counters"
CATALOG = "catalog_definition_snapshot"
INCIDENT = "stored_incident_window_summary"
HISTORY = "bounded_metric_history"

#: history window constants -- MUST equal the literals in
#: ``evidence_incident.render_history`` (checked by the DESC1 tests: the
#: backend passes the same ``now`` and the opener sees the same start/end).
HISTORY_LOOKBACK_S = 900.0
HISTORY_PRE_BASELINE_S = 120.0
HISTORY_STEP_S = 3.0
HISTORY_METRICS = tuple(EI._HISTORY_QUERIES)   # pg_locks_count_sum, active_sessions, idle_in_transaction_sessions

INCIDENT_ELAPSED_REFERENCE = ("peak_elapsed_s = seconds after the incident poller's baseline sample "
                              "(taken just before the anomaly workload started)")
HISTORY_ELAPSED_REFERENCE = ("peak_elapsed_s = seconds relative to the incident poller's baseline moment "
                             "(negative = before it); when no poller ran, relative to the query window start")

_MS_COLUMNS = frozenset({"total_exec_time", "mean_exec_time", "max_statement_mean_exec_time",
                         "max_single_exec_time"})
_STATEMENT_TIME_SCOPE = ("cumulative counters of the statement history since statistics collection "
                         "began for this database; not limited to the incident")
_STATEMENT_UNITS = ("total_exec_time, mean_exec_time and max_*_exec_time in milliseconds; "
                    "calls and rows are counts")

# ---------------------------------------------------------------------------
# per-tool facts (columns are checked against the registry allowlists)
# ---------------------------------------------------------------------------
TOOL_FACTS: dict[str, dict[str, Any]] = {
    "pg_stat_statements_insert_projection": {
        "operation_class": CUMULATIVE,
        "columns": ("matching_statement_count", "calls", "rows", "total_exec_time", "mean_exec_time",
                    "max_rows_per_call", "max_total_rows_per_statement"),
        "summary": ("Cumulative statement-history aggregate (pg_stat_statements) over ALL INSERT "
                    "statements of the workload account, combined into ONE row"),
        "detail": ("matching_statement_count = number of distinct INSERT statements combined; calls and rows "
                   "are their sums; total_exec_time = summed execution time and mean_exec_time = total/calls, "
                   "both in milliseconds; max_rows_per_call = largest per-statement average rows per call; "
                   "max_total_rows_per_statement = largest cumulative rows of one statement. Counters "
                   "accumulate over the whole statistics period, not only the incident; mean and maxima "
                   "are empty when no statement matched"),
        "time_scope": _STATEMENT_TIME_SCOPE,
        "aggregation": "all matching INSERT statements of the workload account combined into one row",
        "units": _STATEMENT_UNITS,
        "profile_tag": "cumulative INSERT statement aggregate, one row, times in ms",
    },
    "pg_locks": {
        "operation_class": CURRENT,
        "columns": ("pid", "state", "wait_event_type", "wait_event", "lock_count", "waiting_lock_count",
                    "n_blocking_pids"),
        "summary": ("Instantaneous snapshot at read time of every server session except your own read "
                    "(pg_stat_activity joined with pg_locks and pg_blocking_pids), one row per session"),
        "detail": ("pid, state and the session's current wait_event_type/wait_event; lock_count = locks "
                   "held or awaited by that session at that instant; waiting_lock_count = its not-yet-granted "
                   "locks; n_blocking_pids = how many other sessions currently block it. No history: a later "
                   "read can differ"),
        "time_scope": "instantaneous view at collected_at; no history is kept in this projection",
        "aggregation": "one row per server session (own read excluded); counts are per session",
        "units": "counts; wait events are text",
        "profile_tag": "current per-session lock/wait snapshot",
    },
    "blocking_session_projection": {
        "operation_class": CURRENT,
        "columns": ("blocked_pid", "wait_event_type", "wait_event", "blocking_pid"),
        "summary": ("Instantaneous snapshot at read time of blocked-to-blocking session pairs, one row per "
                    "(blocked_pid, blocking_pid) pair with the blocked session's wait event"),
        "detail": "No rows means no session was blocked at that instant; earlier blocking leaves no trace here",
        "time_scope": "instantaneous view at collected_at; no history",
        "aggregation": "one row per (blocked session, blocking session) pair",
        "units": "process ids and wait-event text",
        "profile_tag": "current blocked-to-blocking PID pairs",
    },
    V2.UPDATE_TOOL: {
        "operation_class": CUMULATIVE,
        "columns": ("matching_statement_count", "calls", "rows", "total_exec_time", "mean_exec_time",
                    "max_statement_mean_exec_time", "max_single_exec_time"),
        "summary": ("Cumulative statement-history aggregate (pg_stat_statements) over ALL UPDATE statements "
                    "of the workload account, combined into ONE row (possibly several distinct statements)"),
        "detail": ("matching_statement_count = distinct UPDATE statements combined; calls and rows are their "
                   "sums; total_exec_time = summed execution time; mean_exec_time = total/calls; "
                   "max_statement_mean_exec_time = largest per-statement mean; max_single_exec_time = "
                   "longest single execution. All times in milliseconds. This is UPDATE activity, not "
                   "SELECT/FETCH data; the counters persist after the incident and accumulate over the whole "
                   "statistics period"),
        "time_scope": _STATEMENT_TIME_SCOPE + "; persists after the incident",
        "aggregation": "all matching UPDATE statements of the workload account combined into one row",
        "units": _STATEMENT_UNITS,
        "profile_tag": "cumulative UPDATE statement aggregate, one row, times in ms",
    },
    "pg_stat_all_tables": {
        "operation_class": CURRENT,
        "columns": ("table_name", "n_live_tup", "n_dead_tup", "n_tup_ins", "n_tup_upd", "n_tup_del",
                    "last_vacuum", "last_autovacuum", "last_analyze", "last_autoanalyze", "vacuum_count",
                    "autovacuum_count", "analyze_count", "autoanalyze_count", "phase", "heap_blks_total",
                    "heap_blks_scanned", "heap_blks_vacuumed"),
        "summary": ("Per-table statistics read at collection time from pg_stat_all_tables restricted to "
                    "non-system schemas, one row per table"),
        "detail": ("n_live_tup and n_dead_tup are the planner's current estimates; n_tup_ins/upd/del and "
                   "vacuum_count/autovacuum_count/analyze_count/autoanalyze_count are cumulative counters; "
                   "last_vacuum/last_autovacuum/last_analyze/last_autoanalyze are timestamps of the latest "
                   "run (empty = none recorded); phase/heap_blks_total/heap_blks_scanned/heap_blks_vacuumed "
                   "are filled only while a plain VACUUM of that table is running at read time"),
        "time_scope": ("current values at collected_at; tuple/vacuum counters are cumulative, progress "
                       "columns are momentary"),
        "aggregation": "one row per table (non-system schemas)",
        "units": "tuple and block counts; timestamps",
        "profile_tag": "current per-table tuple and vacuum/analyze statistics (non-system schemas)",
    },
    "pg_stat_user_tables": {
        "operation_class": CURRENT,
        "columns": ("table_name", "n_live_tup", "n_dead_tup", "n_tup_ins", "n_tup_upd", "n_tup_del",
                    "last_vacuum", "last_autovacuum", "last_analyze", "last_autoanalyze", "vacuum_count",
                    "autovacuum_count", "analyze_count", "autoanalyze_count", "phase", "heap_blks_total",
                    "heap_blks_scanned", "heap_blks_vacuumed"),
        "summary": ("Per-table statistics read at collection time from pg_stat_user_tables (user tables "
                    "only), one row per table; same columns and meaning as pg_stat_all_tables"),
        "detail": ("n_live_tup/n_dead_tup are estimates; n_tup_ins/upd/del and the vacuum/analyze counts are "
                   "cumulative counters; last_* are timestamps of the latest run; the phase/heap_blks_* "
                   "columns are filled only while a plain VACUUM of that table is running at read time"),
        "time_scope": ("current values at collected_at; tuple/vacuum counters are cumulative, progress "
                       "columns are momentary"),
        "aggregation": "one row per user table",
        "units": "tuple and block counts; timestamps",
        "profile_tag": "current per-table tuple and vacuum/analyze statistics (user tables)",
    },
    "pg_stat_progress_vacuum": {
        "operation_class": CURRENT,
        "columns": ("pid", "datid", "relid", "phase", "heap_blks_total", "heap_blks_scanned",
                    "heap_blks_vacuumed", "index_vacuum_count", "max_dead_tuples", "num_dead_tuples"),
        "summary": ("Progress of plain VACUUM commands running at read time (pg_stat_progress_vacuum), "
                    "one row per running vacuum"),
        "detail": ("phase and heap block/dead-tuple progress of that vacuum; NO rows when no plain VACUUM "
                   "is running at that instant, so a finished vacuum leaves nothing here. VACUUM FULL and "
                   "CLUSTER are reported by pg_stat_progress_cluster instead"),
        "time_scope": "instantaneous view at collected_at; rows exist only while a plain VACUUM runs",
        "aggregation": "one row per running plain VACUUM",
        "units": "block and tuple counts; phase text",
        "profile_tag": "plain VACUUM in progress right now (rows only while running)",
    },
    V2.PROGRESS_CLUSTER_TOOL: {
        "operation_class": CURRENT,
        "columns": ("pid", "datid", "relid", "command", "phase", "cluster_index_relid",
                    "heap_tuples_scanned", "heap_tuples_written", "heap_blks_total", "heap_blks_scanned",
                    "index_rebuild_count"),
        "summary": ("Progress of VACUUM FULL or CLUSTER commands running at read time "
                    "(pg_stat_progress_cluster), one row per running command"),
        "detail": ("command says which of VACUUM FULL / CLUSTER is running; phase, tuples scanned/written, "
                   "heap blocks and index_rebuild_count show its progress. NO rows when none is running at "
                   "that instant. Distinct from plain VACUUM progress (pg_stat_progress_vacuum)"),
        "time_scope": "instantaneous view at collected_at; rows exist only while VACUUM FULL/CLUSTER runs",
        "aggregation": "one row per running VACUUM FULL or CLUSTER",
        "units": "tuple and block counts; command/phase text",
        "profile_tag": "VACUUM FULL / CLUSTER in progress right now (rows only while running)",
    },
    "pg_stat_statements_vacuum_projection": {
        "operation_class": CUMULATIVE,
        "columns": ("matching_statement_count", "calls", "rows", "total_exec_time", "mean_exec_time",
                    "max_rows_per_call", "max_total_rows_per_statement"),
        "summary": ("Cumulative statement-history aggregate (pg_stat_statements) over ALL VACUUM and VACUUM "
                    "FULL statements of the workload account, combined into ONE row"),
        "detail": ("matching_statement_count = distinct VACUUM/VACUUM FULL statements recorded; calls = how "
                   "often they ran; total_exec_time and mean_exec_time in milliseconds; rows and the two "
                   "row maxima are normally 0/empty for vacuum. A completed vacuum persists here even after "
                   "progress views are empty; mean and maxima are empty when no statement matched"),
        "time_scope": _STATEMENT_TIME_SCOPE + "; persists after the vacuum finished",
        "aggregation": "all matching VACUUM / VACUUM FULL statements of the workload account combined into one row",
        "units": _STATEMENT_UNITS,
        "profile_tag": "cumulative VACUUM / VACUUM FULL statement aggregate, one row, times in ms",
    },
    V2.RELOPTIONS_TOOL: {
        "operation_class": CATALOG,
        "columns": ("table_name", "reloptions"),
        "summary": ("Catalog snapshot at read time of the storage options of every ordinary table in the "
                    "public schema (pg_class.reloptions), one row per table"),
        "detail": ("reloptions lists per-table settings such as autovacuum_enabled=false or fillfactor; an "
                   "empty value means server defaults apply. These are settings only, not vacuum progress "
                   "and not how often vacuum ran"),
        "time_scope": "current catalog settings at collected_at",
        "aggregation": "one row per ordinary table of the public schema",
        "units": "option text",
        "profile_tag": "current storage/autovacuum options per public table",
    },
    "pg_stat_user_indexes": {
        "operation_class": USAGE,
        "columns": ("schemaname", "table_name", "index_name", "idx_scan", "idx_tup_read", "idx_tup_fetch"),
        "summary": ("Cumulative index-usage counters read at collection time from pg_stat_user_indexes "
                    "(user indexes), one row per index, ordered by idx_scan ascending"),
        "detail": ("idx_scan = index scans since statistics collection began; idx_tup_read = index entries "
                   "returned; idx_tup_fetch = live table rows fetched by those scans. idx_scan = 0 means the "
                   "index was never used in the statistics period; the counters are not per incident"),
        "time_scope": "cumulative counters since statistics collection began, read at collected_at",
        "aggregation": "one row per index",
        "units": "scan and tuple counts",
        "profile_tag": "cumulative per-index scan/tuple counters (user indexes)",
    },
    "pg_stat_all_indexes": {
        "operation_class": USAGE,
        "columns": ("schemaname", "table_name", "index_name", "idx_scan", "idx_tup_read", "idx_tup_fetch"),
        "summary": ("Cumulative index-usage counters read at collection time from pg_stat_all_indexes "
                    "restricted to non-system schemas, one row per index, ordered by idx_scan ascending"),
        "detail": ("same counters as pg_stat_user_indexes (idx_scan, idx_tup_read, idx_tup_fetch since "
                   "statistics collection began); the two views normally list the same user indexes"),
        "time_scope": "cumulative counters since statistics collection began, read at collected_at",
        "aggregation": "one row per index (non-system schemas)",
        "units": "scan and tuple counts",
        "profile_tag": "cumulative per-index scan/tuple counters (non-system schemas)",
    },
    "pg_indexes": {
        "operation_class": CATALOG,
        "columns": ("schemaname", "tablename", "indexname", "indexdef"),
        "summary": ("Catalog snapshot of index definitions in non-system schemas (pg_indexes), one row per "
                    "index with its CREATE INDEX text"),
        "detail": "definitions only: no usage counts, no size, no plan information",
        "time_scope": "current catalog definitions at collected_at",
        "aggregation": "one row per index",
        "units": "definition text",
        "profile_tag": "index definitions (catalog)",
    },
    "fetch_workload_aggregate_projection": {
        "operation_class": CUMULATIVE,
        "columns": ("matching_statement_count", "calls", "rows", "total_exec_time", "mean_exec_time",
                    "max_rows_per_call", "max_total_rows_per_statement"),
        "summary": ("Cumulative statement-history aggregate (pg_stat_statements) over ALL SELECT statements "
                    "of the workload account, combined into ONE row"),
        "detail": ("matching_statement_count = distinct SELECT statements combined; calls and rows are their "
                   "sums; total_exec_time = summed execution time and mean_exec_time = total/calls, both in "
                   "milliseconds; max_rows_per_call = largest per-statement average rows per call; "
                   "max_total_rows_per_statement = largest cumulative rows of one statement. Counters "
                   "accumulate over the whole statistics period, not only the incident; mean and maxima "
                   "are empty when no statement matched"),
        "time_scope": _STATEMENT_TIME_SCOPE,
        "aggregation": "all matching SELECT statements of the workload account combined into one row",
        "units": _STATEMENT_UNITS,
        "profile_tag": "cumulative SELECT statement aggregate, one row, times in ms",
    },
}

_INCIDENT_PROFILE_TAG = "stored incident-window baseline/peak/last summary, not a live re-query"
_HISTORY_PROFILE_TAG = "bounded Prometheus lock/session history ending at read time"


def signal_source_of(projection: str) -> str:
    """Signal source of a tool from the frozen registries, independent of
    whether ``evidence_channels_v2.install()`` has run in this process (the
    v1 map only learns the v2 tools at install time)."""
    if projection.startswith(V2.INCIDENT_PREFIX):
        return "incident_snapshot_series"
    if projection == V2.HISTORY_TOOL:
        return "metric_history"
    if projection in V2.NEW_SQL_TOOLS:
        return V2.NEW_SQL_TOOLS[projection][3]
    return TOOL_SIGNAL_SOURCE.get(projection, "live_view")


# ---------------------------------------------------------------------------
# incident summary semantics (derived from the frozen registry)
# ---------------------------------------------------------------------------
def _agg_phrase(how: str, ident: str | None) -> str:
    if how == "value":
        return "value of the single aggregate row"
    if how == "sum":
        return "sum over rows"
    if how == "max":
        return f"maximum over rows, the row's {ident} in brackets" if ident else "maximum over rows"
    if how == "count_rows":
        return "row count"
    if how == "count_zero":
        return "rows whose value is 0"
    if how == "count_nonempty":
        return "rows with a non-empty value"
    if how.startswith("count_eq:"):
        return f"rows equal to {how.split(':', 1)[1]}"
    if how == "text_first":
        return "text of the first row"
    if how == "text_first_nonempty":
        return f"first non-empty text, its {ident} in brackets" if ident else "first non-empty text"
    return how


def incident_metric_legend(channel: str) -> str:
    """``tool [key metric]: aggregation: metric, metric; ...`` for every polled
    tool of the channel, metrics grouped by how they aggregate the rows."""
    parts = []
    for ch, tool in V2.polled_tools():
        if ch != channel:
            continue
        key_col, key_how = V2.PEAK_KEY[tool]
        groups: dict[str, list[str]] = {}
        for name, _col, how, ident in V2.INCIDENT_METRICS.get(tool, []):
            groups.setdefault(_agg_phrase(how, ident), []).append(name)
        body = "; ".join(f"{phrase}: {', '.join(names)}" for phrase, names in groups.items())
        parts.append(f"{tool} [key metric {key_col}, {_agg_phrase(key_how, None)}] {body}")
    return " | ".join(parts)


def incident_peak_rule(channel: str) -> str:
    keys = "; ".join(f"{tool}: {V2.PEAK_KEY[tool][0]} ({_agg_phrase(V2.PEAK_KEY[tool][1], None)})"
                     for ch, tool in V2.polled_tools() if ch == channel)
    return ("peak = each metric's value at the poll where its tool's key metric was highest (earliest such "
            "poll), not necessarily that metric's own maximum; if the key metric never changed, the peak "
            f"poll is the baseline poll. Key metrics: {keys}")


def incident_description(channel: str) -> str:
    return (f"Stored incident-window summary for {channel}; NOT a new query of the current database. While "
            f"the anomaly workload ran, every SQL projection of this channel was sampled every "
            f"{EI.POLL_SECONDS:g} s: baseline = the sample taken just before the workload started, last = "
            "the latest sample (taken just after it ended). Rows: tool | metric | baseline | peak | "
            "peak_elapsed_s | last. peak = the metric's value at the poll where that tool's key metric was "
            "highest (earliest such poll), which is not necessarily the metric's own maximum; peak_elapsed_s "
            "= seconds of that poll after the baseline sample. Rows whose baseline, peak and last are all "
            "zero or empty are omitted. Metric names ending in _ms are milliseconds; _sum = sum over rows; "
            "_max[name] = maximum over rows with the row's table/index name in brackets; row-count metrics "
            f"count rows. Per tool: {incident_metric_legend(channel)}. "
            "Signal source: incident_snapshot_series.")


def history_description() -> str:
    metrics = ", ".join(HISTORY_METRICS)
    return ("Metric history from this run's own Prometheus (scraped every 3 s), queried once per read over a "
            "bounded lookback window: it ends at your read time and starts at the later of "
            f"{HISTORY_PRE_BASELINE_S:g} s before the incident baseline sample and "
            f"{HISTORY_LOOKBACK_S / 60:g} minutes before the read (never the whole server lifetime); the exact "
            "query start and end are returned as measurement_window. Rows: metric | baseline | peak | "
            f"peak_elapsed_s | last | samples for {metrics} (all counts). baseline = the first sample at or "
            "after the incident baseline moment; peak = that metric's own highest sample, so peaks of "
            "different metrics can lie at different times; peak_elapsed_s = seconds of that peak relative to "
            "the incident baseline moment (negative = before it); last = the most recent sample; samples = "
            "number of points Prometheus returned inside the window. Signal source: metric_history.")


# ---------------------------------------------------------------------------
# function descriptions and profile text
# ---------------------------------------------------------------------------
def function_description(projection: str, channel: str) -> str:
    # Identity and collection semantics appear once; column names already
    # explained in the body are not repeated in a second complete list.
    if projection.startswith(V2.INCIDENT_PREFIX):
        body = incident_description(channel)
        tail = "collected_at = summary serve time, not incident time."
    elif projection == V2.HISTORY_TOOL:
        body = history_description()
        tail = "collected_at = range-query return time."
    else:
        f = TOOL_FACTS[projection]
        body = f"{f['summary']}. {f['detail']}."
        missing = [c for c in f['columns'] if not re.search(rf"(?<![\w]){re.escape(c)}(?![\w])", body)]
        if missing:
            body += " Other columns: " + ", ".join(missing) + "."
        tail = (f"Class: {f['operation_class']}; source: {signal_source_of(projection)}. "
                "Fixed read-only query; actual rows returned. collected_at = query return time, not incident start.")
    return f"Authorized projection '{projection}' of {channel}. {body} {tail}"


def profile_tag(projection: str) -> str:
    if projection.startswith(V2.INCIDENT_PREFIX):
        return _INCIDENT_PROFILE_TAG
    if projection == V2.HISTORY_TOOL:
        return _HISTORY_PROFILE_TAG
    return TOOL_FACTS[projection]["profile_tag"]


def authorized_projections(role: str, acl_cfg: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The dispatcher rule (RC11 ACL x v2 offered order); v2 order is static
    so this is usable before ``install()`` and identical after it."""
    allowed = ACL.authorized_channels(RC_ARM, role, acl_cfg)
    out = []
    for channel, tools in V2.offered_tool_order().items():
        if channel in allowed:
            for tool in tools:
                out.append((channel, tool))
    return out


def profile_views(role: str, acl_cfg: Mapping[str, Any]) -> str:
    """``{AUTHORIZED_VIEWS}`` for the RC11 template, from the actual offer."""
    projections = authorized_projections(role, acl_cfg)
    if not projections:
        raise ValueError(f"role {role!r} has no authorized projection under {RC_ARM}")
    channels = sorted({ch for ch, _t in projections}, key=list(V2.offered_tool_order()).index)
    if len(channels) != 1:
        raise ValueError(f"role {role!r} spans {channels}; RC11 grants exactly one channel")
    items = ", ".join(tool for _ch, tool in projections)
    return (f"{channels[0]}, read only through these tools (listed in the order offered): {items}. "
            "Tool descriptions give operation, time scope, aggregation and units")


_NAME_RE_CACHE: dict[str, re.Pattern] = {}


def tools_listed_in_profile(text: str) -> list[str]:
    """Projection names mentioned in a profile text, in order of first
    appearance (word-bounded, so pg_indexes never matches inside
    pg_stat_user_indexes)."""
    names = [t for tools in V2.offered_tool_order().values() for t in tools]
    found = []
    for name in names:
        pat = _NAME_RE_CACHE.get(name)
        if pat is None:
            pat = _NAME_RE_CACHE[name] = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
        m = pat.search(text)
        if m:
            found.append((m.start(), name))
    return [n for _pos, n in sorted(found)]


# ---------------------------------------------------------------------------
# result semantics (stamped by the dispatcher, carried by the runtime)
# ---------------------------------------------------------------------------
def result_semantics(projection: str) -> dict[str, str]:
    if projection.startswith(V2.INCIDENT_PREFIX):
        return {
            "operation_class": INCIDENT,
            "time_scope": (f"stored samples every {EI.POLL_SECONDS:g} s while the anomaly workload ran; "
                           "baseline = sample just before it started, last = latest sample after it ended; "
                           "not a live re-query"),
            "aggregation": ("per (tool, metric): value at the baseline poll, at the tool's peak poll and "
                            "at the last poll; _sum/_max[name]/row-count metrics aggregate that tool's rows"),
            "units": "metrics ending in _ms are milliseconds; others are counts or text",
        }
    if projection == V2.HISTORY_TOOL:
        return {
            "operation_class": HISTORY,
            "time_scope": (f"Prometheus range query ({HISTORY_STEP_S:g} s step) from measurement_window[0] "
                           "to measurement_window[1]: a bounded lookback ending at the read time"),
            "aggregation": ("per metric: baseline = first sample at/after the incident baseline moment, "
                            "peak = that metric's own highest sample, last = latest sample, samples = "
                            "points returned"),
            "units": "counts of locks/sessions; peak_elapsed_s in seconds",
        }
    f = TOOL_FACTS[projection]
    return {"operation_class": f["operation_class"], "time_scope": f["time_scope"],
            "aggregation": f["aggregation"], "units": f["units"]}


# ---------------------------------------------------------------------------
# capability catalog (DESC1 wording of the EV2R catalog: units, bounded
# history, peak rule; everything else of the guidance config is inherited)
# ---------------------------------------------------------------------------
INCIDENT_CAPABILITY_COMMON = (
    "A stored incident-window summary of these projections is also readable through the incident tool of "
    "this channel: baseline (the sample taken just before the anomaly workload started), peak (each metric's "
    "value at the poll where its projection's key metric was highest, with that poll's elapsed seconds since "
    "the baseline sample; not necessarily the metric's own maximum) and last (the latest sample, taken just "
    "after the workload ended), sampled every 3 seconds; it is a stored summary, not a new query.")

CATALOG_DESC1: dict[str, dict[str, str]] = {
    "INSERT": {
        "directly_observable": (
            "Cumulative INSERT-workload aggregates in one row (all matching statements of the workload "
            "account combined; counters accumulate over the whole statistics period, not only the "
            "incident): matching statement count, calls, rows, total and mean execution time in "
            "milliseconds, maximum statement-average rows per call, and maximum total rows per statement. "
            + INCIDENT_CAPABILITY_COMMON),
        "unavailable_here": ("SQL text, query identity, affected tables, query plans, measurement-window "
                             "boundaries, or UPDATE/DELETE history from this projection."),
        "signal_scope": "cumulative_operation_class_aggregate_not_one_incident",
    },
    "FETCH": {
        "directly_observable": (
            "Cumulative SELECT-workload aggregates in one row (all matching statements of the workload "
            "account combined; counters accumulate over the whole statistics period, not only the "
            "incident): matching statement count, calls, rows, total and mean execution time in "
            "milliseconds, maximum statement-average rows per call, and maximum total rows per statement. "
            + INCIDENT_CAPABILITY_COMMON),
        "unavailable_here": ("SQL predicates, query identity, affected tables, EXPLAIN plans, actual index "
                             "selection, or I/O telemetry. Elapsed seconds in the incident snapshot are "
                             "relative to the baseline sample taken just before the anomaly workload "
                             "started, not wall-clock incident boundaries."),
        "signal_scope": "cumulative_operation_class_aggregate_not_one_incident",
    },
    "LOCK": {
        "directly_observable": (
            "Current per-session state and wait events, lock and waiting-lock counts, number of blocking "
            "PIDs, and blocked-to-blocking PID pairs (instantaneous views at read time); cumulative "
            "UPDATE-workload aggregates in one row (statement count, calls, rows, total and mean execution "
            "time, maximum per-statement mean and maximum single execution time, all times in "
            "milliseconds), which persist after the incident; and a metric history of total locks, active "
            "sessions and idle-in-transaction sessions scraped every 3 seconds over a bounded lookback "
            "window ending at the read time (at most the last 15 minutes), with each metric's baseline, its "
            "own peak and that peak's elapsed seconds relative to the incident baseline sample, its last "
            "value and the number of samples. " + INCIDENT_CAPABILITY_COMMON),
        "unavailable_here": ("Transaction age, snapshot horizon, SQL text, affected tables, lock modes, "
                             "query plans, or the duration of an idle-in-transaction state."),
        "signal_scope": "current_projection_plus_persistent_update_aggregate_and_metric_history",
    },
    "VACUUM": {
        "directly_observable": (
            "VACUUM and VACUUM FULL statement history for the workload in one cumulative row (statement "
            "count, calls, total and mean time in milliseconds) -- the primary trace of a completed vacuum; "
            "table-level estimated live/dead tuples and cumulative change counters, vacuum and analyze "
            "history counters/timestamps, current plain-VACUUM progress and phases (rows only while one "
            "runs), current VACUUM FULL / CLUSTER progress (rows only while one runs), and per-table "
            "storage options such as autovacuum_enabled (settings, not progress or run counts). "
            + INCIDENT_CAPABILITY_COMMON),
        "unavailable_here": ("Specific index names or measured I/O/maintenance cost from a vacuum phase, "
                             "transaction age, visibility-map contents, query plans, or a guaranteed "
                             "cross-schema table match from table_name alone."),
        "signal_scope": "statement_history_first_then_table_statistics_and_current_progress",
    },
    "REDUNDANT_INDEX": {
        "directly_observable": (
            "Schema/table/index names, index definitions, and cumulative index scan, tuple-read and "
            "tuple-fetch counts (since statistics collection began, not per incident) from the authorized "
            "projections. " + INCIDENT_CAPABILITY_COMMON),
        "unavailable_here": ("A particular query's execution plan or index choice, measured maintenance "
                             "cost, complete constraint ownership, or measurement-window boundaries."),
        "signal_scope": "definitions_and_cumulative_usage_not_query_level_causality",
    },
}


def catalog_diff(base_catalog: Mapping[str, Mapping[str, str]]) -> dict[str, list[str]]:
    """Which catalog fields DESC1 rewords per role (for the design record)."""
    out: dict[str, list[str]] = {}
    for role, cat in CATALOG_DESC1.items():
        changed = [k for k in ("directly_observable", "unavailable_here", "signal_scope")
                   if " ".join(str(base_catalog[role][k]).split()) != " ".join(str(cat[k]).split())]
        out[role] = changed
    return out


# ---------------------------------------------------------------------------
# guards and identity
# ---------------------------------------------------------------------------
_MANDATE_RE = re.compile(
    r"\b(you must|must read|always read|never read|read [a-z_ ]* first|first read|start with|"
    r"choose (?:the )?cause|select (?:the )?cause|exclude (?:the )?cause|rule out|"
    r"the answer is|the cause is|conclude that)\b", re.IGNORECASE)


def assert_no_behaviour_mandate(text: str, *, where: str) -> None:
    m = _MANDATE_RE.search(text)
    if m:
        raise ValueError(f"behaviour mandate {m.group(0)!r} in {where}")


def all_descriptions() -> dict[str, str]:
    return {t: function_description(t, ch) for ch, tools in V2.offered_tool_order().items() for t in tools}


def describe_all(acl_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Everything an actor can be told about a tool, for the record."""
    roles = ("INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX", "FETCH")
    return {
        "description_policy_id": DESCRIPTION_POLICY_ID,
        "runtime_metadata_version": RUNTIME_METADATA_VERSION,
        "function_descriptions": all_descriptions(),
        "profile_views_by_role": {r: profile_views(r, acl_cfg) for r in roles},
        "result_semantics": {t: result_semantics(t) for tools in V2.offered_tool_order().values() for t in tools},
        "incident_peak_rule_by_channel": {ch: incident_peak_rule(ch) for ch in V2.offered_tool_order()},
        "incident_elapsed_reference": INCIDENT_ELAPSED_REFERENCE,
        "history_elapsed_reference": HISTORY_ELAPSED_REFERENCE,
        "history_window": {"lookback_s": HISTORY_LOOKBACK_S, "pre_baseline_s": HISTORY_PRE_BASELINE_S,
                           "step_s": HISTORY_STEP_S, "metrics": list(HISTORY_METRICS)},
        "capability_catalog": CATALOG_DESC1,
    }


def descriptions_sha256(acl_cfg: Mapping[str, Any]) -> str:
    body = describe_all(acl_cfg)
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_against_registry() -> dict[str, Any]:
    """Every offered tool has a description; hand-written columns equal the
    registry allowlists; no behaviour mandate anywhere. Requires the v2
    registry to be installed (column allowlists of the new tools)."""
    V2.assert_installed()
    offered = [t for tools in V2.offered_tool_order().values() for t in tools]
    problems = []
    for t in offered:
        if t.startswith(V2.INCIDENT_PREFIX) or t == V2.HISTORY_TOOL:
            continue
        if t not in TOOL_FACTS:
            problems.append(f"no facts for {t}")
            continue
        if set(TOOL_FACTS[t]["columns"]) != set(EC.ALLOWED_COLUMNS[t]):
            problems.append(f"columns of {t} differ from the registry allowlist")
        if TOOL_FACTS[t]["operation_class"] == CUMULATIVE and not (set(TOOL_FACTS[t]["columns"]) & _MS_COLUMNS):
            problems.append(f"{t}: cumulative aggregate without a time column")
    for t in TOOL_FACTS:
        if t not in offered:
            problems.append(f"facts for unoffered tool {t}")
    for ch, tools in V2.offered_tool_order().items():
        for t in tools:
            assert_no_behaviour_mandate(function_description(t, ch), where=f"function description of {t}")
    for role, cat in CATALOG_DESC1.items():
        for k, v in cat.items():
            assert_no_behaviour_mandate(v, where=f"catalog {role}.{k}")
    if problems:
        raise ValueError("; ".join(problems))
    return {"offered_tools": offered, "described_sql_tools": sorted(TOOL_FACTS),
            "incident_tools": [t for t in offered if t.startswith(V2.INCIDENT_PREFIX)],
            "history_tool": V2.HISTORY_TOOL}


def offered_projections_by_channel() -> dict[str, list[str]]:
    return {ch: list(tools) for ch, tools in V2.offered_tool_order().items()}


def sequence_equal(a: Sequence[str], b: Sequence[str]) -> bool:
    return list(a) == list(b)
