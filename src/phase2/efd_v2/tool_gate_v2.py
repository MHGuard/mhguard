"""Deterministic actor tool gate for EVIDENCE_FIRST_DELIBERATION_V2.

The P3 gate (``src/phase2/tool_gate.py``, D-PREFLIGHT-QUERYDB-01) allows only
``new_communication_session`` and ``communicate_to`` and is left untouched for
the frozen path. V2 adds a read/send/end decision surface (spec section 7), so
this gate allows, and ONLY allows:

* the communication tools ``new_communication_session`` / ``communicate_to``;
* the V2 control tools ``end_session`` / ``skip_contact`` / ``skip_read``;
* one ``read_<projection>`` tool per APPROVED fixed projection of the
  evidence-channel contract (``evidence_channels.PROJECTION_SQL``), whose SQL
  is fixed, scrubbed and column-allowlisted. Which of them an actor is
  actually OFFERED is decided per actor by the read dispatcher through the
  existing ACL; the gate is the default-deny outer bound.

The generic upstream ``query_db`` action stays blocked: arbitrary SQL never
reaches the model surface, and ``startswith('SELECT')`` is not an ACL.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from evidence_channels import PROJECTION_SQL, SUPERSEDED_PROJECTION_SQL

READ_TOOL_PREFIX = "read_"

COMMUNICATION_TOOL_NAMES: frozenset[str] = frozenset({
    "new_communication_session",
    "communicate_to",
})
CONTROL_TOOL_NAMES: frozenset[str] = frozenset({
    "end_session",
    "skip_contact",
    "skip_read",
})
#: Only ACTIVE projections; superseded ones are never offered.
READ_TOOL_NAMES: frozenset[str] = frozenset(
    f"{READ_TOOL_PREFIX}{name}" for name in PROJECTION_SQL
    if name not in SUPERSEDED_PROJECTION_SQL)

ALLOWED_TOOL_NAMES: frozenset[str] = (
    COMMUNICATION_TOOL_NAMES | CONTROL_TOOL_NAMES | READ_TOOL_NAMES)
BLOCKED_TOOL_NAMES: frozenset[str] = frozenset({"query_db"})

DECISION = "EFD-V2-TOOL-GATE-01"


def _name_of(tool: Any) -> str | None:
    if not isinstance(tool, dict):
        return None
    if isinstance(tool.get("function"), dict):
        return tool["function"].get("name")
    return tool.get("name")


def read_tool_name(projection: str) -> str:
    return f"{READ_TOOL_PREFIX}{projection}"


def projection_of(tool_name: str) -> str | None:
    """The projection a read tool names, or None for a non-read tool."""
    if isinstance(tool_name, str) and tool_name.startswith(READ_TOOL_PREFIX):
        return tool_name[len(READ_TOOL_PREFIX):]
    return None


def filter_offered_tools(tools: list | None) -> tuple[list, list[str], list[str]]:
    """Remove every non-allowlisted tool BEFORE the model sees the schema."""
    if not tools:
        return ([], [], [])
    kept, offered, removed = [], [], []
    for t in tools:
        name = _name_of(t)
        if name in ALLOWED_TOOL_NAMES:
            kept.append(t)
            offered.append(name)
        else:
            removed.append(name if name is not None else "<unnamed>")
    return (kept, offered, removed)


def is_blocked(tool_name: str | None) -> bool:
    """Default-deny: anything not allowlisted is blocked."""
    if tool_name is None:
        return False
    return tool_name not in ALLOWED_TOOL_NAMES


def block_reason(tool_name: str) -> str:
    if tool_name in BLOCKED_TOOL_NAMES:
        return (f"{tool_name!r} is the generic MARBLE database action; "
                f"{DECISION} keeps it off the V2 tool surface. Reads reach "
                "data only through the actor-aware dispatcher over the fixed, "
                "scrubbed evidence projections.")
    return (f"{tool_name!r} is not in the V2 allowlist; default-deny under "
            f"{DECISION}.")


def contract() -> dict:
    return {
        "decision": DECISION,
        "scope": "EVIDENCE_FIRST_DELIBERATION_V2 runtime only",
        "allowed_tool_names": sorted(ALLOWED_TOOL_NAMES),
        "read_tool_names": sorted(READ_TOOL_NAMES),
        "blocked_tool_names": sorted(BLOCKED_TOOL_NAMES),
        "policy": "default-deny; removed from the offered schema AND denied on call",
        "read_scope_policy": "per actor, by the dispatcher through tool_acl "
                             "(exclusive under RC01/RC11); this gate is the "
                             "outer bound only",
        "upstream_checkout_modified": False,
        "planner_receives_tools": False,
    }


def contract_sha256() -> str:
    return hashlib.sha256(
        json.dumps(contract(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
