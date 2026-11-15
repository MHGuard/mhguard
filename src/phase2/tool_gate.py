"""Deterministic actor tool gate for the G1 RC mechanism preflight (section A1).

F-QUERYDB-ACTOR-BYPASS-01: the pinned environment registers a generic
`query_db(sql)` action; `BaseAgent.act` builds its tool list from
`env.action_handler_descriptions` (base_agent.py:140-143) and offers every entry
to the model with `tool_choice="auto"`. A live model could therefore execute
arbitrary SQL on a connection that is neither role-separated, nor
ACL-checked, nor scrubbed, nor recorded in the snapshot -- entirely outside the
evidence contract. The scripted worker cannot emit such a call, so every
arm-invariance and access claim from the dry canaries held only under scripted
generation.

USER DECISION D-PREFLIGHT-QUERYDB-01: for the G1 RC mechanism preflight ONLY,
the generic action is REMOVED from the tool schema the model ever sees, and a
hallucinated call to it is blocked and logged by this deterministic wrapper.

Deliberately NOT done, because it was explicitly forbidden:
  * routing generic SQL into an arbitrary-SQL ACL parser;
  * presenting generic SQL as a substitute for the fixed evidence projections;
  * modifying the pinned upstream checkout (the filter lives here, on the
    project side of the model boundary).

Scope: G1 preflight. A future G2 native-tool experiment is a separate decision,
and the limitation L-PREFLIGHT-NATIVE-TOOL-01 records that this preflight
therefore says nothing about behaviour under unrestricted native tool use.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

# The ONLY tool names an actor may be offered in this preflight. Communication
# is the mechanism under study, so it stays; everything else is denied by
# default, which means a newly registered upstream action cannot silently
# appear in the actor's tool schema.
ALLOWED_TOOL_NAMES: frozenset[str] = frozenset({
    "new_communication_session",
    "communicate_to",
})

# Named explicitly so the artifact says WHY, not merely "not allowlisted".
BLOCKED_TOOL_NAMES: frozenset[str] = frozenset({
    "query_db",
})

DECISION = "D-PREFLIGHT-QUERYDB-01"


class ToolGateViolation(Exception):
    """A blocked tool call reached execution. Never raised in normal operation:
    the gate denies before dispatch."""


def _name_of(tool: Any) -> str | None:
    """Extract the tool name from an OpenAI-style tool description."""
    if not isinstance(tool, dict):
        return None
    if isinstance(tool.get("function"), dict):
        return tool["function"].get("name")
    return tool.get("name")


def filter_offered_tools(tools: list | None) -> tuple[list, list[str], list[str]]:
    """Remove every non-allowlisted tool BEFORE the model sees the schema.

    Returns (filtered_tools, offered_names, removed_names). `offered_names` is
    what the model was actually shown and is recorded on every request.
    """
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
    """Default-deny: anything not allowlisted is blocked, whether or not it is
    on the explicit blocklist."""
    if tool_name is None:
        return False          # a plain text completion is not a tool call
    return tool_name not in ALLOWED_TOOL_NAMES


def block_reason(tool_name: str) -> str:
    if tool_name in BLOCKED_TOOL_NAMES:
        return (f"{tool_name!r} is the generic MARBLE database action; "
                f"{DECISION} removes it from the G1 preflight tool surface. "
                "Evidence reaches actors only through preregistered "
                "channel-snapshot deliveries.")
    return (f"{tool_name!r} is not in the preflight allowlist "
            f"{sorted(ALLOWED_TOOL_NAMES)}; default-deny under {DECISION}.")


def contract() -> dict:
    return {
        "decision": DECISION,
        "scope": "G1 RC mechanism preflight only",
        "allowed_tool_names": sorted(ALLOWED_TOOL_NAMES),
        "blocked_tool_names": sorted(BLOCKED_TOOL_NAMES),
        "policy": "default-deny; removed from the offered schema AND denied on call",
        "upstream_checkout_modified": False,
        "planner_receives_tools": False,
        "not_done": ["routing generic SQL through an ACL parser",
                     "substituting generic SQL for fixed evidence projections"],
    }


def contract_sha256() -> str:
    return hashlib.sha256(
        json.dumps(contract(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
