#!/usr/bin/env python3
"""Verify EV2R-DESC1 description delivery and metadata propagation from the
RECORDED provider inputs of a stage root (dry run or live). Static, no
provider, no Docker.

Per unit and actor, from source_stream.json (exact request payloads),
consultation_context.json, agent_memory.json and episode_record.json:

  A. profile tool list == offered read tools (first own read) == recorded
     offer == the actor's capability card (as its neighbours see it);
  B. every offered function description equals the DESC1 text;
  C. every tool message carries the typed keys plus signal_source /
     semantics (and peak_rule / elapsed_reference for incident tools,
     history_range + actual query range for the history tool);
  D. every own-observation memory event carries the same metadata;
  E. later requests of the same actor render the metadata with the
     observation (omitted observations are counted, never failed);
  F. contact requests carry that actor's contact guidance (DESC1 cards);
  G. session requests carry the partner's card.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import yaml  # noqa: E402
import evidence_channels as EC  # noqa: E402
import evidence_channels_v2 as V2  # noqa: E402
from efd_v2 import tool_descriptions_desc1 as TD  # noqa: E402
from efd_v2.tool_gate_v2 import projection_of  # noqa: E402

_ACTOR_RE = re.compile(r'^You are "(agent\d+)"')
_SESSION_RE = re.compile(r"Current conversation \(session [0-9a-f]{8}\) with (agent\d+)")
TYPED_KEYS = {"status", "tool", "channel", "row_count", "columns", "collected_at", "measurement_window",
              "snapshot_id", "observation_id", "result_text", "truncated_for_prompt"}


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _actor_of(payload) -> str | None:
    msgs = payload.get("messages") or []
    if msgs and msgs[0].get("role") == "system":
        m = _ACTOR_RE.match(msgs[0].get("content") or "")
        return m.group(1) if m else None
    return None


def _user_text(payload) -> str:
    return "\n".join((m.get("content") or "") for m in payload.get("messages", []) if m.get("role") == "user")


def _tool_class(tool: str) -> str:
    if tool.startswith(V2.INCIDENT_PREFIX):
        return "incident"
    if tool == V2.HISTORY_TOOL:
        return "history"
    return "sql"


def check_tool_payload(payload: dict) -> list[str]:
    problems = []
    tool = payload.get("tool") or ""
    if payload.get("status") not in ("observed", "observed_empty"):
        return problems                       # denied/error results carry no semantics by design
    missing = TYPED_KEYS - set(payload)
    if missing:
        problems.append(f"{tool}: typed keys missing {sorted(missing)}")
    if not payload.get("signal_source"):
        problems.append(f"{tool}: signal_source missing")
    sem = payload.get("semantics")
    if not isinstance(sem, dict) or set(sem) != {"operation_class", "time_scope", "aggregation", "units"}:
        problems.append(f"{tool}: semantics missing/incomplete")
    elif tool in EC.TOOL_CHANNEL and sem != TD.result_semantics(tool):
        problems.append(f"{tool}: semantics differ from the DESC1 text")
    cls = _tool_class(tool)
    if cls == "incident":
        if payload.get("elapsed_reference") != TD.INCIDENT_ELAPSED_REFERENCE:
            problems.append(f"{tool}: incident elapsed_reference missing")
        if not payload.get("peak_rule"):
            problems.append(f"{tool}: peak_rule missing")
        if not (isinstance(payload.get("measurement_window"), list) and payload.get("snapshot_id")):
            problems.append(f"{tool}: poller window/snapshot id missing")
    elif cls == "history":
        hr = payload.get("history_range")
        if not isinstance(hr, dict) or not hr.get("query_start_utc") or not hr.get("query_end_utc"):
            problems.append(f"{tool}: history_range query start/end missing")
        elif payload.get("measurement_window") != [hr["query_start_utc"], hr["query_end_utc"]]:
            problems.append(f"{tool}: measurement_window is not the query range")
        if payload.get("elapsed_reference") != TD.HISTORY_ELAPSED_REFERENCE:
            problems.append(f"{tool}: history elapsed_reference missing")
    else:
        if "peak_rule" in payload or "history_range" in payload:
            problems.append(f"{tool}: sql tool carries incident/history-only metadata")
    return problems


def _guidance_blocks_present(guidance: str, text: str) -> bool:
    """Peer-order amendment (2026-09-10): the contact guidance may list the
    neighbour cards in the shown (per-decision) order. Accept the request when
    the header, EVERY card block and the common/role tail are present verbatim."""
    lines = guidance.split("\n")
    card_idx = [i for i, ln in enumerate(lines) if ln.startswith("- agent")]
    if not card_idx:
        return False
    header = "\n".join(lines[:card_idx[0]])
    tail = "\n".join(lines[card_idx[-1] + 1:])

    def norm(line: str):
        # identical-role neighbours are merged into ONE card line listing their ids in the shown order
        m = re.match(r"^- ((?:agent\d+(?:, )?)+) \(public role (.*)$", line)
        return (tuple(sorted(m.group(1).split(", "))), m.group(2)) if m else line
    want = {norm(lines[i]) for i in card_idx}
    have = {norm(ln) for ln in text.split("\n") if ln.startswith("- agent") and "(public role " in ln}
    return header in text and tail in text and want <= have


def verify_unit(unit_dir: Path) -> dict:
    rec = _j(unit_dir / "episode_record.json") or {}
    ctx = _j(unit_dir / "consultation_context.json") or {}
    mem = _j(unit_dir / "agent_memory.json") or {}
    stream = _j(unit_dir / "source_stream.json") or {}
    out = {"unit_dir": str(unit_dir), "unit_id": rec.get("unit_id"), "status": rec.get("status"),
           "checks": {}, "problems": [], "counts": Counter()}
    events = []
    for i, e in enumerate(stream.get("events") or []):
        rp = e.get("request_payload")
        if not isinstance(rp, str):
            continue
        try:
            payload = json.loads(rp)
        except Exception:  # noqa: BLE001
            continue
        events.append((i, e.get("call_class"), payload, _actor_of(payload)))
    if not events:
        out["problems"].append("no request payloads recorded")
        return out
    # cards: actor -> tools listed on its card (as any neighbour sees it)
    card_tools = {}
    for owner, cards in (ctx.get("capability_cards_by_actor") or {}).items():
        for c in cards:
            card_tools.setdefault(c["actor_id"], [projection_of(t) for t in c["authorized_read_tools"]])
    offered_rec = rec.get("read_tools_offered") or {}
    # ---- A/B: first read offer per actor
    a_rows = []
    seen = set()
    for i, cc, payload, actor in events:
        tools = payload.get("tools") or []
        reads = [t for t in tools if t["function"]["name"].startswith("read_")]
        if not actor or not reads or actor in seen:
            continue
        seen.add(actor)
        offered = [projection_of(t["function"]["name"]) for t in reads]
        listed = TD.tools_listed_in_profile(payload["messages"][0]["content"])
        desc_ok = all(t["function"]["description"] == TD.function_description(
            projection_of(t["function"]["name"]), EC.TOOL_CHANNEL.get(projection_of(t["function"]["name"]), ""))
            for t in reads)
        recorded = [projection_of(x) for x in offered_rec.get(actor, [])] if offered_rec else None
        row = {"actor": actor, "event_index": i, "call_class": cc, "offered": offered, "profile_listed": listed,
               "card_listed": card_tools.get(actor), "recorded_offer": recorded,
               "profile_matches_offer": listed == offered,
               "card_matches_offer": card_tools.get(actor) == offered if actor in card_tools else None,
               "recorded_matches_offer": recorded == offered if recorded is not None else None,
               "descriptions_are_desc1": desc_ok}
        a_rows.append(row)
        if not row["profile_matches_offer"]:
            out["problems"].append(f"{actor}: profile lists {listed} but offer is {offered}")
        if row["card_matches_offer"] is False:
            out["problems"].append(f"{actor}: card lists {card_tools.get(actor)} but offer is {offered}")
        if row["recorded_matches_offer"] is False:
            out["problems"].append(f"{actor}: recorded offer differs from the payload offer")
        if not desc_ok:
            out["problems"].append(f"{actor}: a function description differs from the DESC1 text")
    out["checks"]["A_B_profile_offer_card_descriptions"] = a_rows
    out["counts"]["actors_with_read_offer"] = len(a_rows)
    # ---- C: tool messages
    seen_obs = {}
    c_problems = []
    for i, cc, payload, actor in events:
        for m in payload.get("messages") or []:
            if m.get("role") != "tool":
                continue
            try:
                tp = json.loads(m.get("content") or "")
            except Exception:  # noqa: BLE001
                c_problems.append(f"{actor}: non-JSON tool message")
                continue
            oid = tp.get("observation_id")
            if oid in seen_obs:
                continue
            seen_obs[oid] = (actor, i, tp)
            out["counts"][f"tool_messages_{_tool_class(tp.get('tool') or '')}"] += 1
            c_problems.extend(f"{actor}: {p}" for p in check_tool_payload(tp))
    out["checks"]["C_tool_message_problems"] = c_problems
    out["problems"].extend(c_problems)
    # ---- D: memory events
    d_problems = []
    mem_obs = {}
    for actor, a in mem.items():
        for e in a.get("memory_events") or []:
            if e.get("type") != "own_observation":
                continue
            mem_obs[e.get("observation_id")] = (actor, e)
            out["counts"][f"memory_observations_{_tool_class(e.get('tool') or '')}"] += 1
            d_problems.extend(f"{actor}: memory {p}" for p in check_tool_payload(dict(e, result_text="", truncated_for_prompt=False)))
    out["checks"]["D_memory_event_problems"] = d_problems
    out["problems"].extend(d_problems)
    # ---- E: later renderings
    rendered, omitted, e_problems = 0, 0, []
    for oid, (actor, idx, tp) in seen_obs.items():
        if tp.get("status") not in ("observed", "observed_empty"):
            continue
        later = [(i, payload) for i, cc, payload, a in events if a == actor and i > idx and oid in _user_text(payload)]
        if not later:
            omitted += 1
            continue
        rendered += 1
        text = _user_text(later[0][1])
        line = next((ln for ln in text.splitlines() if oid in ln), "")
        if ", meta=" in line:
            from efd_v2.compact_memory_desc1 import resolve_metadata, metadata_of
            try:
                if resolve_metadata(text, oid) != metadata_of(tp):
                    e_problems.append(f"{actor}: rendering of {oid} changes metadata")
            except (KeyError, ValueError, StopIteration) as exc:
                e_problems.append(f"{actor}: rendering of {oid} has unresolved metadata: {exc}")
        else:  # preserved pre-compaction DESC1 captures
            cls = _tool_class(tp.get("tool") or "")
            need = ["source=" + str(tp.get("signal_source")), "semantics=operation_class: "]
            if cls == "incident":
                need += ["peak_rule=", "elapsed_reference="]
            if cls == "history":
                need += ["history_range=query_start_utc: "]
            for n in need:
                if n not in line:
                    e_problems.append(f"{actor}: rendering of {oid} ({tp.get('tool')}) lacks {n!r}")
    out["checks"]["E_rendering"] = {"rendered_later": rendered, "never_rendered_later": omitted, "problems": e_problems}
    out["problems"].extend(e_problems)
    # ---- F/G: contact guidance and session cards
    contact_ok = contact_n = session_ok = session_n = 0
    cg = ctx.get("contact_guidance_by_actor") or {}
    sg = ctx.get("session_guidance_by_pair") or {}
    for i, cc, payload, actor in events:
        names = [t["function"]["name"] for t in (payload.get("tools") or [])]
        text = _user_text(payload)
        if "new_communication_session" in names and actor:
            contact_n += 1
            if cg.get(actor) and (cg[actor] in text or _guidance_blocks_present(cg[actor], text)):
                contact_ok += 1
        elif "communicate_to" in names and actor:
            session_n += 1
            m = _SESSION_RE.search(text)
            partner = m.group(1) if m else None
            cand = [v for k, v in sg.items() if actor in k and (partner or "") in k]
            if any(v in text for v in cand):
                session_ok += 1
    out["checks"]["F_contact_guidance_present"] = {"requests": contact_n, "with_guidance": contact_ok}
    out["checks"]["G_session_partner_card_present"] = {"requests": session_n, "with_card": session_ok}
    if contact_n and contact_ok != contact_n:
        out["problems"].append(f"contact guidance present in {contact_ok}/{contact_n} contact requests")
    if session_n and session_ok != session_n:
        out["problems"].append(f"partner card present in {session_ok}/{session_n} session requests")
    # DESC1 catalog markers actually reach the model
    contact_texts = [_user_text(p) for i, cc, p, a in events if "new_communication_session" in
                     [t["function"]["name"] for t in (p.get("tools") or [])]]
    out["checks"]["desc1_catalog_markers_in_contact_prompts"] = {
        "requests": len(contact_texts),
        "milliseconds": sum("milliseconds" in t for t in contact_texts),
        "bounded_lookback": sum("bounded lookback" in t for t in contact_texts),
        "stored_summary_not_new_query": sum("not a new query" in t for t in contact_texts),
        "server_started_wording": sum("since the server started" in t for t in contact_texts)}
    out["counts"] = dict(out["counts"])
    out["all_pass"] = not out["problems"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, help="stage root with unit directories")
    ap.add_argument("--unit", type=Path, action="append", help="one unit directory (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    V2.install()
    units = list(a.unit or [])
    if a.root:
        units += sorted(p for p in a.root.iterdir() if p.is_dir() and (p / "episode_record.json").is_file())
    results = [verify_unit(u) for u in units]
    summary = {"schema": "ev2r-desc1-provider-capture-verification-v1", "description_policy_id": TD.DESCRIPTION_POLICY_ID,
               "units": len(results), "units_all_pass": sum(r.get("all_pass", False) for r in results),
               "units_with_problems": [r["unit_id"] for r in results if not r.get("all_pass", False)],
               "counts": dict(sum((Counter(r.get("counts") or {}) for r in results), Counter())),
               "results": results}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=1, default=str))
    return 0 if summary["units"] and summary["units_all_pass"] == summary["units"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
