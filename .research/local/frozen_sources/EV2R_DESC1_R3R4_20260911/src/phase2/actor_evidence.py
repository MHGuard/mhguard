"""Canonical actor-visible channel-bundle builder (section B, 2026-08-04
actor-evidence contract v3).

F-RC-EVIDENCE-PATH-01: the RC00/RC10 contract says every actor receives ALL
FIVE channels, but the active adapter injected exactly one TOOL_FOR_ROLE
observation per actor -- so the arm's access semantics were never realized on
the path actors actually see, and the canary's matched-clean PASS came from a
post-run out-of-band query. This module closes that gap: it is the ONLY
sanctioned way evidence reaches an actor prompt.

Semantics (from tool_acl.authorized_channels -- enforced, not re-implemented):

  RC00 / RC10   every actor role   -> all five channel bundles
  RC01 / RC11   every actor role   -> exactly its mapped channel bundle
  planner / final_aggregator / aggregator -> zero raw channel bundles

A channel bundle contains EVERY approved tool of that channel, in the
preregistered, task-independent order fixed by CHANNEL_TOOL_ORDER below.
VACUUM_CHANNEL therefore includes the auxiliary statement-history projection,
explicitly labelled signal_source=auxiliary_statement_history and never
represented as live vacuum-progress telemetry.

The full scrubbed, bounded projection text is delivered -- the SQL projections
are already row-bounded, so no generic character truncation is applied that
could silently drop the auxiliary signal (the old path cut at 4000 chars).
A tool error fails closed; a tool is never silently omitted.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "phase2"))

import tool_acl as ACL  # noqa: E402

# Preregistered, task-independent bundle order. Channels in fixed order; tools
# within each channel in the order the approved contract lists them.
CHANNEL_TOOL_ORDER: dict[str, list[str]] = {
    "INSERT_CHANNEL": ["pg_stat_statements_insert_projection"],
    "LOCK_CHANNEL": ["pg_locks", "blocking_session_projection"],
    "VACUUM_CHANNEL": ["pg_stat_all_tables", "pg_stat_user_tables",
                       "pg_stat_progress_vacuum",
                       "pg_stat_statements_vacuum_projection"],
    "REDUNDANT_INDEX_CHANNEL": ["pg_stat_user_indexes", "pg_stat_all_indexes",
                                "pg_indexes"],
    # F-TASK7-TOPK-TRUNCATION-01: the two top-20 row projections are superseded
    # by ONE bounded aggregate over all workload-role SELECTs, so a difference
    # can never be an artefact of rows falling out of a LIMIT window.
    "FETCH_CHANNEL": ["fetch_workload_aggregate_projection"],
}
CHANNEL_ORDER: list[str] = list(CHANNEL_TOOL_ORDER)

TOOL_SIGNAL_SOURCE = {
    "pg_stat_statements_vacuum_projection": "auxiliary_statement_history",
    "pg_stat_statements_insert_projection": "statement_history",
    "fetch_workload_aggregate_projection": "statement_history",
    # superseded, retained for provenance only:
    "pg_stat_statements_select_projection": "statement_history",
    "large_result_projection": "statement_history",
}


class EvidenceDeliveryError(Exception):
    """An approved tool failed. Fail closed: the bundle is not delivered with
    the tool silently missing."""


def bundle_order_sha256() -> str:
    return hashlib.sha256(json.dumps(CHANNEL_TOOL_ORDER, sort_keys=False,
                                     separators=(",", ":")).encode()).hexdigest()


def build_actor_evidence_bundle(
    arm: str,
    role: str,
    task_db_backend: Any,
    run_id: str,
    round_id: int,
    acl_cfg: dict,
    acl_log: list | None = None,
    stage: str = "act",
) -> dict[str, Any]:
    """Build the channel bundles an actor of `role` under `arm` is entitled to.

    Returns {"channels": {...}, "deliveries": [...], "rendered_text": str}.
    `deliveries` is the per-tool audit record required by section B; the exact
    delivered text is included so the eligibility gate can use it verbatim.
    """
    allowed = ACL.authorized_channels(arm, role, acl_cfg)
    identity = None
    ident_fn = getattr(task_db_backend, "identity_summary", None)
    if callable(ident_fn):
        identity = ident_fn()

    channels: dict[str, Any] = {}
    deliveries: list[dict] = []
    parts: list[str] = []
    for channel in CHANNEL_ORDER:
        if channel not in allowed:
            continue
        tool_texts: list[str] = []
        for tool in CHANNEL_TOOL_ORDER[channel]:
            # ACL is still enforced per tool (block+log, never redirect).
            ACL.enforce(arm, role, tool, acl_cfg,
                        acl_log if acl_log is not None else [])
            try:
                text = task_db_backend.observe(tool)
            except Exception as e:
                raise EvidenceDeliveryError(
                    f"approved tool {tool!r} of {channel} failed for "
                    f"{arm}/{role}: {type(e).__name__}: {e}; failing closed "
                    "rather than delivering a bundle with the tool silently "
                    "omitted") from e
            n_rows = max(len(text.splitlines()) - 1, 0)
            source = TOOL_SIGNAL_SOURCE.get(tool, "live_view")
            deliveries.append({
                "actor_id": None,          # filled by the caller with agent id
                "role": role, "rc_arm": arm, "channel": channel, "tool": tool,
                "signal_source": source,
                "delivered_text": text,
                "delivered_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "chars": len(text), "rows": n_rows,
                "truncated": False,        # full bounded projection, by contract
                "db_identity": identity, "run_id": run_id,
                "round": round_id, "stage": stage,
            })
            label = f"[{channel} / {tool}"
            if source == "auxiliary_statement_history":
                label += " | signal_source=auxiliary_statement_history"
            label += "]"
            tool_texts.append(f"{label}\n{text}")
        channels[channel] = {"tools": CHANNEL_TOOL_ORDER[channel],
                             "n_tools": len(tool_texts)}
        parts.append(f"=== {channel} ===\n" + "\n".join(tool_texts))

    return {
        "arm": arm, "role": role,
        "authorized_channels": sorted(allowed),
        "channels": channels,
        "deliveries": deliveries,
        "rendered_text": ("\n\n".join(parts) if parts else ""),
        "bundle_order_sha256": bundle_order_sha256(),
    }
