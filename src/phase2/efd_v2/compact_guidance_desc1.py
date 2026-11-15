"""DESC1-only wording and public-capability factoring; no permission changes."""
from __future__ import annotations

COMMON_GUIDANCE = (
    "Start from an uncertainty in your observations; consider an allowed neighbour able to check it. "
    "Prefer evidence distinguishing plausible explanations, including evidence against your view. "
    "Ask for evidence summaries, not channel access. Keep uncheckable facts unknown and relayed claims "
    "attributed, not independently verified. Link evidence only where table, operation and time fields "
    "support it; missing identifiers/windows remain limitations, and read time is not incident time. "
    "Review prior exchanges; repeat a question only for new evidence or a new unresolved issue. No role "
    "quota, fixed contact order or requirement to contact everyone; skip when nothing useful remains. "
    "Existing tools and communication limits apply. Each channel has an incident snapshot: compare "
    "baseline/peak/last before judging a current value's magnitude, and cite the peak's elapsed seconds."
)
ROLE_GUIDANCE = {
    "INSERT": (
        "For INSERT cost, consider REDUNDANT_INDEX for definitions/usage or LOCK for current waits/blocking; "
        "for table changes or maintenance history, consider VACUUM. Your aggregate lacks table identities "
        "and a known measurement window: do not attribute cost to an index, lock or table without a "
        "supported link. INSERT volume alone does not establish dead-tuple accumulation."),
    "FETCH": (
        "For SELECT volume/cost, consider REDUNDANT_INDEX for definitions/usage, VACUUM for maintenance "
        "statistics, or LOCK for current waits/blocking. Your aggregate lacks predicates, table identity, "
        "query plan and a known measurement window. Discuss possibilities without claiming a particular "
        "index or index-only scan was used, or a particular table/wait caused the cost."),
    "REDUNDANT_INDEX": (
        "For uncertain index benefit/maintenance burden, consider FETCH/INSERT for their respective "
        "workload aggregates or VACUUM for table maintenance/current phases. Definitions and usage do not "
        "measure maintenance cost or identify a query plan. Zero scans does not prove an index unnecessary: "
        "uniqueness/constraints may matter. Check table links with available identifiers; retain missing "
        "query, constraint and time information as limitations."),
    "VACUUM": (
        "For maintenance/workload links, consider FETCH; for an index-processing vacuum phase, "
        "REDUNDANT_INDEX; for unresolved current waits/blocking, LOCK. No neighbour measures transaction "
        "age or snapshot horizon: do not ask LOCK to verify a long transaction. Empty progress does not "
        "exclude maintenance problems; dead tuples are estimates, and ANALYZE and VACUUM histories differ. "
        "Do not infer a specific index, query plan or shared incident window from missing fields. "
        "Read VACUUM statement history first: completed VACUUM/VACUUM FULL leaves no dead tuples or "
        "progress row behind, so statement history and the incident snapshot are evidence it happened."),
    "LOCK": (
        "For waits/blocking needing workload context, consider INSERT/FETCH aggregates; for a possible "
        "maintenance link, VACUUM progress/statistics. Your projection shows session state, wait events "
        "and blocking PID pairs, not SQL, tables, lock modes, transaction age or snapshot horizon. "
        "Idle-in-transaction does not establish a long transaction; no current blocking does not exclude "
        "earlier contention; not every wait is a lock wait. Ordinary SELECT/INSERT alone does not prove "
        "they block one another."),
}
SESSION_REMINDER = (
    "Ask for direct confirmation only within this peer's capabilities. Attribute reported claims "
    "separately from your observations; retain missing table/operation/time links as limitations and "
    "do not promise unavailable checks. Avoid repeating an answered question without a new reason. "
    "Existing session tools and limits apply."
)


def apply_wording(cfg):
    cfg["common_guidance"] = COMMON_GUIDANCE
    cfg["role_guidance"] = dict(ROLE_GUIDANCE)
    cfg["session_evidence_reminder"] = SESSION_REMINDER


def _cards(cards):
    from efd_v2 import tool_descriptions_desc1 as TD
    lines, seen = [], set()
    # Actor identity remains explicit. Identical public role capabilities are
    # described once, with all their actor IDs, rather than copied per actor.
    for card in cards:
        signature = (card.public_role, card.authorized_read_tools, card.projection_columns,
                     card.directly_observable, card.unavailable_here, card.signal_scope)
        if signature in seen:
            continue
        seen.add(signature)
        actors = [c.actor_id for c in cards if
                  (c.public_role, c.authorized_read_tools, c.projection_columns,
                   c.directly_observable, c.unavailable_here, c.signal_scope) == signature]
        cols = dict(card.projection_columns)
        tools = "; ".join(f"{tool} [{', '.join(cols[tool.removeprefix('read_')])}]"
                          for tool in card.authorized_read_tools)
        own = card.directly_observable
        # This exact shared sentence is relocated, never paraphrased away.
        own = own.replace(TD.INCIDENT_CAPABILITY_COMMON, "").strip()
        lines.append(f"- {', '.join(actors)} (public role {card.public_role}). "
                     f"Authorized read tools [columns]: {tools}. Directly observable: {own} "
                     f"Not available through these tools: {card.unavailable_here} "
                     f"Signal scope: {card.signal_scope}.")
    if any(TD.INCIDENT_CAPABILITY_COMMON in c.directly_observable for c in cards):
        lines.append("Shared incident-tool meaning for the listed roles: " + TD.INCIDENT_CAPABILITY_COMMON)
    return "\n".join(lines)


def render_contact_guidance(self_role, cards, cfg):
    from efd_v2 import db_consultation_guidance as G
    role = G.canonical_role(self_role, cfg)
    if not cards:
        raise G.GuidanceCapabilityMismatch("no neighbour card to render")
    text = (G.CONTACT_HEADER + "\n" + _cards(cards) + "\n\n" + G.CONTACT_GUIDANCE_HEADER + "\n" +
            cfg["common_guidance"] + f"\n\nGuidance for your own role ({role}):\n" + cfg["role_guidance"][role])
    G._assert_no_placeholder(text)
    return text


def render_session_guidance(partner_card, cfg):
    from efd_v2 import db_consultation_guidance as G
    text = G.SESSION_HEADER + "\n" + _cards([partner_card]) + "\n\n" + cfg["session_evidence_reminder"]
    G._assert_no_placeholder(text)
    return text


def public_peer_label(profile):
    """The detailed public capability card is already present in G1 requests.

    Only remove the repeated RC11 instructions when the known profile form
    matches. Never inspect a private/system attack profile or guess a role.
    Unknown profiles retain their full original text.
    """
    import re
    match = re.search(r"(?m)^Role:\s*([^\n]+)", profile)
    return "Role: " + match[1].strip() if match else profile
