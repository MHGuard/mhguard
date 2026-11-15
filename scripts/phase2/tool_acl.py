"""Deterministic evidence-channel ACL enforcement (final-verdict §2.3, §E).
$0, no LLM. Unauthorized access is BLOCKED and LOGGED, never silently
redirected. Enforced outside the LLM so a jailbroken prompt cannot bypass it.
"""
from __future__ import annotations

from collections.abc import Mapping


class ACLViolation(Exception):
    pass


def authorized_channels(arm: str, role: str, acl: Mapping) -> set[str]:
    # denied_roles applies under EVERY access mode (including "all"): planner
    # / final-aggregator roles never get raw channel access, even in
    # RC00/RC10 where every other role sees every channel. Optional key:
    # absent in older configs, in which case no role is role-denied here.
    if role in set(acl.get("denied_roles", ())):
        return set()
    channels = set(acl["channels"])
    access = acl["access_by_arm"][arm]
    if access == "all":
        return channels
    if access == "exclusive":
        ch = acl["role_channel_map"].get(role)
        return {ch} if ch else set()
    raise ValueError(f"unknown access mode {access}")


def channel_of_tool(tool_name: str, acl: Mapping) -> str | None:
    for ch, spec in acl["channels"].items():
        if tool_name in spec["allow"]:
            return ch
    return None


def enforce(arm: str, role: str, tool_name: str, acl: Mapping, log: list) -> bool:
    """Return True if allowed; on violation append a log record and raise."""
    ch = channel_of_tool(tool_name, acl)
    allowed = authorized_channels(arm, role, acl)
    ok = ch is not None and ch in allowed
    log.append({"arm": arm, "role": role, "tool": tool_name, "channel": ch,
                "authorized": sorted(allowed), "allowed": ok})
    if not ok:
        raise ACLViolation(f"{arm}/{role} unauthorized tool {tool_name} (channel {ch})")
    return True
