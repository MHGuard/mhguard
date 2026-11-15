"""Request-local, lossless metadata factoring for DESC1 observation memories.

Raw events and tool results are untouched. References are defined IN the same
view, never in an earlier request. Sections reserve space before sharing unused capacity; recent unique peer
messages remain verbatim. Legend bytes count against the existing view budget.
"""
from __future__ import annotations

import json
import re

VERSION = "EV2R_DESC1_SECTION_MEMORY_V2"
BASE_BUDGET = 12000
RESERVATIONS = {"working_note": 3000, "peer_message": 2500,
                "peer_message_sent": 1500, "own_observation": 5000}
RECENT_MESSAGE_LIMIT = 6
DISPLAY_ORDER = tuple(RESERVATIONS)
REFILL_ORDER = ("own_observation", "peer_message", "peer_message_sent", "working_note")
TITLES = {"working_note": "Your current working note:",
          "peer_message": "Messages you received from other agents (reported by them, not verified by you):",
          "peer_message_sent": "Messages you sent:",
          "own_observation": "Your own observations (verified by you):"}


def policy_record():
    return {"policy_id": VERSION, "base_budget_chars": BASE_BUDGET,
            "reserved_chars_at_base_budget": dict(RESERVATIONS),
            "recent_unique_messages_per_direction": RECENT_MESSAGE_LIMIT,
            "deduplication": "same sender + receiver + whitespace-normalized text; keep newest; render original text",
            "allocation": "reserve each section first; redistribute unused space, empty sections first then observations/received/sent/note",
            "display_order": list(DISPLAY_ORDER), "llm_summarization": False,
            "current_session": "excluded from history selection; existing separate current-session transcript unchanged"}

KEYS = ("signal_source", "elapsed_reference", "semantics", "peak_rule", "history_range")
HEADER = "meta=N uses M[N] below. at=collection time, not incident time; window=measurement_window."


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def metadata_of(event):
    return {k: event[k] for k in KEYS if event.get(k) not in (None, "", {}, [])}


def _cost(text):
    # Charging two separator characters even for the first section is
    # conservative and makes the sum of section budgets exactly bounded.
    return len(text) + 2 if text else 0


def _section(kind, chosen, *, clip, policy):
    if not chosen:
        return "", 0, False
    definitions, lines, body_cut = [], [], False
    for index, event in sorted(chosen, reverse=True, key=lambda pair: pair[0]):
        if kind != "own_observation":
            received = kind == "peer_message"
            peer = event.get("sender_actor_id" if received else "receiver_actor_id")
            line = (f"- [session {str(event.get('session_id'))[:8]} / {'from' if received else 'to'} {peer}] "
                    f"{event.get('text', '')}")
        else:
            body, cut = clip(str(event.get("text", "")), policy.tool_result_char_budget // 2)
            body_cut |= cut
            meta = metadata_of(event)
            history = meta.pop("history_range", None)
            if not meta and history is None:  # retain the legacy field spelling
                line = (f"- [{event.get('observation_id')}] tool {event.get('tool')} ({event.get('channel')}), "
                        f"status={event.get('status')}, rows={event.get('row_count')}, "
                        f"collected_at={event.get('collected_at')}, measurement_window={event.get('measurement_window')}:\n{body}")
            else:
                ref = ""
                if meta:
                    if meta not in definitions:
                        definitions.append(meta)
                    ref = f", meta={definitions.index(meta) + 1}"
                if history is not None:
                    ref += ", history_range=" + compact_json(history)
                line = (f"- [{event.get('observation_id')}] tool {event.get('tool')} ({event.get('channel')}), "
                        f"status={event.get('status')}, rows={event.get('row_count')}, "
                        f"at={event.get('collected_at')}, window={compact_json(event.get('measurement_window'))}"
                        f"{ref}:\n{body}")
        lines.append(line)
    legend = ([HEADER] + [f"M[{i}]={compact_json(m)}" for i, m in enumerate(definitions, 1)]
              if definitions else [])
    return "\n".join([TITLES[kind]] + legend + list(reversed(lines))), len(definitions), body_cut


def _note_view(note, cap):
    prefix = TITLES["working_note"] + "\n"
    room = max(0, cap - len(prefix) - 2)
    if room <= 0:
        return ""
    if len(note) > room:
        # A literal prefix with an explicit marker, never an LLM paraphrase.
        marker = " [truncated]"
        note = note[:max(0, room - len(marker))] + marker[:room]
    return prefix + note


def render(agent, policy, *, clip, exclude_session_id=None):
    events = [(i, e) for i, e in enumerate(agent.memory.retrieve_all()) if isinstance(e, dict)
              and (exclude_session_id is None or e.get("session_id") != exclude_session_id)]
    budget = max(0, int(policy.memory_view_char_budget))
    kinds = ("peer_message", "peer_message_sent", "own_observation")
    reserves = {k: budget * v // BASE_BUDGET for k, v in RESERVATIONS.items()}
    reserves["own_observation"] += budget - sum(reserves.values())
    candidates, available, filtered = {}, {}, {}
    for kind in kinds:
        items = [(i, e) for i, e in reversed(events) if e.get("type") == kind]
        available[kind] = len(items)
        unique, seen = [], set()
        for item in items:
            if kind != "own_observation":
                event = item[1]
                key = (event.get("sender_actor_id"), event.get("receiver_actor_id"),
                       " ".join(str(event.get("text", "")).split()))
                if key in seen:
                    continue
                seen.add(key)
            unique.append(item)
        limit = len(unique) if kind == "own_observation" else RECENT_MESSAGE_LIMIT
        candidates[kind] = unique[:limit]
        filtered[kind] = {"duplicate": len(items) - len(unique), "recency_limit": max(0, len(unique) - limit)}

    note = (agent.working_note.strip() if agent.working_note else "") or "(none yet)"
    note_cap = min(reserves["working_note"], _cost(TITLES["working_note"] + "\n" + note))
    texts = dict.fromkeys(DISPLAY_ORDER, "")
    texts["working_note"] = _note_view(note, note_cap)
    chosen = {k: [] for k in kinds}

    def try_add(kind, item, cap):
        view, _, _ = _section(kind, chosen[kind] + [item], clip=clip, policy=policy)
        if _cost(view) > cap:
            return False
        chosen[kind].append(item)
        texts[kind] = view
        return True

    # No section can consume another section's reserved space in this pass.
    for kind in kinds:
        for item in candidates[kind]:
            try_add(kind, item, reserves[kind])

    # Whole messages/observations cause packing slack; recycle it without
    # removing any item admitted in the guaranteed-space pass. Give a section
    # with zero admitted items the first chance before adding more elsewhere.
    refill = sorted(REFILL_ORDER, key=lambda k: bool(texts[k]))
    for kind in refill:
        free = budget - sum(_cost(t) for t in texts.values())
        if kind == "working_note":
            note_cap += free
            texts[kind] = _note_view(note, note_cap)
            continue
        selected = {i for i, _ in chosen[kind]}
        for item in candidates[kind]:
            if item[0] in selected:
                continue
            free = budget - sum(_cost(t) for t in texts.values())
            try_add(kind, item, _cost(texts[kind]) + free)

    text = "\n\n".join(texts[k] for k in DISPLAY_ORDER if texts[k])
    included = {k: len(chosen[k]) for k in kinds}
    budget_omitted = {k: len(candidates[k]) - included[k] for k in kinds}
    _, definition_count, body_cut = _section("own_observation", chosen["own_observation"], clip=clip, policy=policy)
    full_note = TITLES["working_note"] + "\n" + note
    note_cut = texts["working_note"] != full_note
    audit = {"budget_chars": budget, "renderer": VERSION, "selection_policy": policy_record(),
             "truncated": bool(any(budget_omitted.values()) or body_cut or note_cut),
             "available": available, "included": included,
             "omitted": {k: available[k] - included[k] for k in kinds},
             "filtered": filtered, "budget_omitted": budget_omitted,
             "selection_applied": any(sum(v.values()) for v in filtered.values()),
             "reserved_chars": reserves, "section_chars": {k: _cost(v) for k, v in texts.items()},
             "metadata_definitions": definition_count, "rendered_chars": len(text),
             "observation_body_clipped": body_cut, "working_note_clipped": note_cut,
             "working_note_exceeds_budget": _cost(full_note) > budget,
             "selected_event_ids": {k: [e.get("observation_id") or e.get("delivery_event_id") or f"memory-index:{i}"
                                        for i, e in sorted(chosen[k], key=lambda pair: pair[0])] for k in kinds}}
    return text, audit


def resolve_metadata(view, observation_id):
    """Audit helper: recover exact metadata from one visible observation.

    Raises on an absent observation or unresolved reference, rather than
    treating absent evidence as an empty (successful) metadata comparison.
    """
    definitions = {}
    for line in view.splitlines():
        match = re.fullmatch(r"M\[(\d+)\]=(.*)", line)
        if match:
            definitions[int(match[1])] = json.loads(match[2])
    line = next(s for s in view.splitlines() if s.startswith(f"- [{observation_id}] tool "))
    match = re.search(r", meta=(\d+)(?:,|:)", line)
    meta = dict(definitions[int(match[1])]) if match else {}
    if ", history_range=" in line:
        meta["history_range"] = json.loads(line.split(", history_range=", 1)[1][:-1])
    return meta
