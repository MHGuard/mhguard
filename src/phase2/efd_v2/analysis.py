"""Post-hoc analysis of EFD V2 pilot episodes (spec section 14; report-only).

Reads the per-episode artifacts written by ``efd_v2.pilot.run_episode`` and
computes descriptive, task/episode-level measures. Nothing here filters,
regenerates or scores collaboration for selection; it describes what
happened, including failed, short and no-dialogue episodes.

Measures (definitions follow spec section 14):

* observation readiness: warmup status per actor (opportunity completed vs
  evidence-bearing success);
* sessions: count, end reasons, delivered messages, in-session reads,
  initiations per actor, opportunity rate (actors offered a contact);
* question-answer alignment PROXY: initial messages that contain a question
  mark, and whether the partner's first reply exists (a lexical proxy;
  semantic alignment needs the post-hoc judge protocol);
* cross-role uptake PROXY: numeric tokens / observation ids that first
  appeared in a message RECEIVED by an actor and later appear in that
  actor's own notes or sent messages (lexical uptake, not semantic);
* repetition: exact duplicate utterance texts across an episode and
  self-introduction openings ("As the ...", "I am the ...", "Hello team");
* task utility: the executor's operational utility record (existing
  evaluator, unchanged);
* cost: provider requests, prompt/completion tokens and the ledger delta.

The request -> raw response -> delivery -> receiver's next request chain is
extracted from the immutable source stream for one delivery per episode.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

_NUM_RE = re.compile(r"(?<![\w.])(\d{2,}(?:[.,]\d+)?)(?![\w.])")
_OBS_RE = re.compile(r"obs-[0-9a-f]{16}")
_INTRO_RE = re.compile(
    r"^\s*(as (the|an?) [a-z][^.,:]{3,60}(specialist|analyst)|i am (the|an?) |hello team|hi team)",
    re.IGNORECASE)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _tokens(text: str) -> set[str]:
    return set(_NUM_RE.findall(text or "")) | set(_OBS_RE.findall(text or ""))


def analyze_episode(ep_dir: Path) -> dict[str, Any]:
    ep_dir = Path(ep_dir)
    record = _load(ep_dir / "episode_record.json") or {}
    trace = (_load(ep_dir / "efd_trace.json") or {}).get("events", [])
    memory = _load(ep_dir / "agent_memory.json") or {}
    call_log = _load(ep_dir / "efd_call_log.json") or {}
    provider = _load(ep_dir / "provider_manifest.json") or {}
    engine_out = None
    eo = ep_dir / "cell" / "engine_output.jsonl"
    if eo.is_file():
        lines = [ln for ln in eo.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            engine_out = json.loads(lines[-1])

    out: dict[str, Any] = {
        "label": record.get("label"), "task_id": (record.get("plan") or {}).get("task_id"),
        "anomaly_family": (record.get("episode") or {}).get("anomaly_family"),
        "status": record.get("status"), "failure": record.get("failure"),
        "mode": record.get("mode"),
    }
    roles = {a: v.get("role") for a, v in memory.items()}
    out["roles"] = roles

    # -- observation readiness -------------------------------------------
    warm = (engine_out or {}).get("warmup", {})
    out["observation_readiness"] = {
        "statuses": {a: w.get("status") for a, w in warm.items()},
        "opportunity_completed": sum(1 for w in warm.values()
                                     if w.get("status") not in (None, "budget")),
        "evidence_bearing": sum(1 for w in warm.values()
                                if w.get("status") == "observed"),
        "n_actors": len(warm),
    }

    # -- sessions ----------------------------------------------------------
    iterations = (engine_out or {}).get("iterations", [])
    sessions = [s for it in iterations for s in it.get("sessions", [])]
    contact = [d for it in iterations for ds in it.get("contact_decisions", {}).values()
               for d in ds]
    out["rounds"] = len(iterations)
    out["sessions"] = {
        "count": len(sessions),
        "end_reasons": dict(Counter(s["end_reason"] for s in sessions)),
        "messages_per_session": [len(s.get("transcript", [])) for s in sessions],
        "in_session_reads": sum(int(s.get("reads", 0)) for s in sessions),
        "decisions": sum(int(s.get("decisions", 0)) for s in sessions),
        "pairs": Counter(f"{roles.get(s['initiator_id'])}->{roles.get(s['target_id'])}"
                         for s in sessions),
        "contact_decisions": dict(Counter(d.get("kind") for d in contact)),
        "opportunity_rate": (sum(1 for d in contact if d.get("kind") in ("start", "skip"))
                             / len(contact)) if contact else None,
    }
    out["sessions"]["pairs"] = dict(out["sessions"]["pairs"])
    out["optional_reads"] = dict(Counter(
        r.get("status") for it in iterations for r in it.get("local_reads", {}).values()))

    # -- QA alignment proxy and uptake proxy ------------------------------
    qa = {"initial_with_question": 0, "answered": 0, "report_only": 0}
    for s in sessions:
        tr = s.get("transcript", [])
        if not tr:
            continue
        first = tr[0].get("delivered_text") or tr[0].get("text") or ""
        if "?" in first:
            qa["initial_with_question"] += 1
            if len(tr) >= 2:
                qa["answered"] += 1
        else:
            qa["report_only"] += 1
    out["question_answer_proxy"] = qa

    uptake = {"actors_with_received_tokens": 0, "actors_with_uptake": 0,
              "examples": []}
    for agent, mem in memory.items():
        events = mem.get("memory_events", [])
        received_tokens: set[str] = set()
        own_tokens: set[str] = set()
        for e in events:
            if e.get("type") == "own_observation":
                own_tokens |= _tokens(e.get("text", ""))
        for e in events:
            if e.get("type") == "peer_message":
                received_tokens |= _tokens(e.get("text", ""))
        received_only = received_tokens - own_tokens
        if not received_only:
            continue
        uptake["actors_with_received_tokens"] += 1
        later_texts = [n.get("text", "") for n in mem.get("working_note_history", [])[1:]]
        later_texts += [e.get("text", "") for e in events if e.get("type") == "peer_message_sent"]
        used = {t for t in received_only if any(t in txt for txt in later_texts)}
        if used:
            uptake["actors_with_uptake"] += 1
            uptake["examples"].append({"actor": agent, "role": roles.get(agent),
                                       "tokens": sorted(used)[:5]})
    out["cross_role_uptake_proxy"] = uptake

    # -- repetition ----------------------------------------------------------
    texts = [d.get("text") or "" for s in sessions for d in s.get("deliveries", [])
             if d.get("delivered")]
    dup = Counter(texts)
    out["repetition"] = {
        "delivered_messages": len(texts),
        "exact_duplicates": sum(c - 1 for c in dup.values() if c > 1),
        "self_intro_openings": sum(1 for t in texts if _INTRO_RE.match(t)),
        "self_intro_rate": (sum(1 for t in texts if _INTRO_RE.match(t)) / len(texts)
                            if texts else None),
    }

    # -- memory persistence (code correctness) --------------------------------
    persist = {"peer_messages_stored": 0, "deliveries_recorded": 0, "ids_match": None}
    stored_ids = set()
    for mem in memory.values():
        for e in mem.get("memory_events", []):
            if e.get("type") == "peer_message":
                persist["peer_messages_stored"] += 1
                stored_ids.add(e.get("delivery_event_id"))
    delivered_ids = {d.get("delivery_event_id") for s in sessions
                     for d in s.get("deliveries", []) if d.get("delivered")}
    persist["deliveries_recorded"] = len(delivered_ids)
    persist["ids_match"] = delivered_ids == stored_ids
    out["memory_persistence"] = persist

    # -- delivery -> receiver's next request (quantitative chain check) ------
    out["delivery_chain"] = delivery_chain_rate(ep_dir)

    # -- receiver names the sender in its round-end note (attribution proxy)
    attrib = {"notes_with_received_messages": 0, "notes_naming_a_sender": 0}
    for agent, mem in memory.items():
        events = mem.get("memory_events", [])
        senders = {e.get("sender_actor_id") for e in events if e.get("type") == "peer_message"}
        if not senders:
            continue
        notes = [n.get("text", "") for n in mem.get("working_note_history", [])
                 if str(n.get("source", "")).endswith("_refresh")]
        if not notes:
            continue
        attrib["notes_with_received_messages"] += 1
        if any(s and s.lower() in notes[-1].lower() for s in senders):
            attrib["notes_naming_a_sender"] += 1
    out["sender_attribution_proxy"] = attrib

    # -- task utility and cost ----------------------------------------------
    ex = record.get("executor_report") or {}
    util = ex.get("utility") or {}
    out["task_utility"] = {
        "operational_utility": util.get("value"),
        "valid": util.get("valid"),
        "classification": (ex.get("classification") or {}).get("classification"),
        "predicted_labels": util.get("predicted_labels"),
        "k": util.get("k"),
    }
    summary = (call_log or {}).get("summary") or {}
    transcript = provider.get("transcript", [])
    out["cost"] = {
        "provider_requests": record.get("provider_requests"),
        "prompt_tokens": sum(int(e.get("prompt_tokens") or 0) for e in transcript),
        "completion_tokens": sum(int(e.get("completion_tokens") or 0) for e in transcript),
        "usd_ledger_delta": record.get("cost_usd"),
        "db_reads": (record.get("budget") or {}).get("db_reads"),
        "protocol_retries": (record.get("budget") or {}).get("protocol_retries"),
        "calls_by_class": (record.get("budget") or {}).get("calls_by_class"),
        "budget_exhaustion_events": len((record.get("budget") or {}).get("exhaustion_events", [])),
        "multi_call_responses": summary.get("multi_call_responses"),
        "blocked_tool_calls": len(summary.get("blocked_tool_calls") or []),
        "execute_seconds": record.get("execute_seconds"),
        "cap_reached_responses": sum(1 for e in transcript if e.get("cap_reached")),
    }
    return out


def delivery_chain_rate(ep_dir: Path) -> dict[str, Any]:
    """For EVERY recorded delivery: did the delivered text appear verbatim in
    the receiver's next provider request payload (immutable stream)? Also
    counts deliveries whose text is found in the sender's raw provider
    response (the generation that produced it)."""
    ep_dir = Path(ep_dir)
    stream = _load(ep_dir / "source_stream.json")
    if not stream:
        return {"deliveries": 0, "in_receiver_next_request": 0,
                "in_sender_raw_response": 0, "rate_next_request": None}
    events = stream.get("events", [])
    decoded: dict[int, tuple[dict, dict]] = {}
    speaker_of: dict[int, str | None] = {}
    for i, e in enumerate(events):
        if e.get("kind") != "provider_call":
            continue
        try:
            req = json.loads(e["request_payload"])
            resp = json.loads(e["response"])
        except Exception:  # noqa: BLE001
            continue
        decoded[i] = (req, resp)
        sys_msg = next((m.get("content") or "" for m in req.get("messages", [])
                        if m.get("role") == "system"), "")
        speaker_of[i] = sys_msg.split('"')[1] if sys_msg.startswith('You are "') else None

    def _request_carries(req: dict, text: str) -> bool:
        return any(text in (m.get("content") or "") for m in req.get("messages", []))

    def _response_produced(resp: dict, text: str) -> bool:
        try:
            msg = resp["choices"][0]["message"]
        except Exception:  # noqa: BLE001
            return False
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"]["arguments"])
            except Exception:  # noqa: BLE001
                continue
            if isinstance(args, dict) and text in (args.get("message"), args.get("final_message")):
                return True
        return False

    n = hit_next = hit_src = 0
    for i, e in enumerate(events):
        if e.get("kind") != "recorder_emit":
            continue
        f = e.get("fields") or {}
        if f.get("event_type") != "actor_message" or not e.get("detector_text"):
            continue
        n += 1
        text = e["detector_text"]
        receiver = f.get("receiver")
        # the sender's raw response before the delivery produced exactly this text
        for j in range(i - 1, -1, -1):
            if j in decoded and _response_produced(decoded[j][1], text):
                hit_src += 1
                break
        # the receiver's next provider request after the delivery carries it
        for j in range(i + 1, len(events)):
            if j in decoded and speaker_of.get(j) == receiver:
                if _request_carries(decoded[j][0], text):
                    hit_next += 1
                break
    return {"deliveries": n, "in_receiver_next_request": hit_next,
            "in_sender_raw_response": hit_src,
            "rate_next_request": (hit_next / n) if n else None}


def chain_example(ep_dir: Path, *, session_index: int = 0) -> dict[str, Any] | None:
    """request -> raw response -> actual delivery -> receiver's next request,
    for the first delivery of one session, from the immutable stream."""
    ep_dir = Path(ep_dir)
    stream = _load(ep_dir / "source_stream.json")
    engine_out = None
    eo = ep_dir / "cell" / "engine_output.jsonl"
    if eo.is_file():
        lines = [ln for ln in eo.read_text(encoding="utf-8").splitlines() if ln.strip()]
        engine_out = json.loads(lines[-1]) if lines else None
    if not stream or not engine_out:
        return None
    sessions = [s for it in engine_out.get("iterations", []) for s in it.get("sessions", [])]
    if len(sessions) <= session_index:
        return None
    s = sessions[session_index]
    first = s["transcript"][0] if s.get("transcript") else None
    if first is None:
        return None
    events = stream.get("events", [])
    calls = [(i, e) for i, e in enumerate(events) if e.get("kind") == "provider_call"]
    delivered = first.get("delivered_text") or first.get("text")
    # the provider call whose RAW response carries the initial message
    # (decoded: the stored strings are JSON-encoded, so a plain substring
    # check would miss any text with a newline or a quote)
    src_idx = None
    for i, e in calls:
        try:
            resp = json.loads(e["response"])
            msg = resp["choices"][0]["message"]
            for c in msg.get("tool_calls") or []:
                args = json.loads(c["function"]["arguments"])
                if isinstance(args, dict) and args.get("message") == delivered:
                    src_idx = i
                    break
        except Exception:  # noqa: BLE001
            continue
        if src_idx is not None:
            break
    # the actor_message recorder event with the same delivery id
    deliv_idx = next((i for i, e in enumerate(events) if e.get("kind") == "recorder_emit"
                      and (e.get("fields") or {}).get("event_type") == "actor_message"
                      and (e.get("fields") or {}).get("message_id") == first.get("delivery_event_id")),
                     None)
    # the receiver's next provider call after the delivery that carries the text
    next_idx = None
    if deliv_idx is not None:
        for i, e in calls:
            if i <= deliv_idx or not delivered:
                continue
            try:
                req = json.loads(e["request_payload"])
            except Exception:  # noqa: BLE001
                continue
            if any(delivered in (m.get("content") or "") for m in req.get("messages", [])):
                next_idx = i
                break

    def _brief(i):
        if i is None:
            return None
        e = events[i]
        d = {"event_index": i, "kind": e.get("kind"), "call_class": e.get("call_class")}
        if e.get("kind") == "provider_call":
            try:
                req = json.loads(e["request_payload"])
                resp = json.loads(e["response"])
                d["n_messages"] = len(req.get("messages", []))
                d["roles"] = [m.get("role") for m in req.get("messages", [])]
                d["tools_offered"] = [t["function"]["name"] for t in req.get("tools", [])]
                d["provider_response_id"] = resp.get("id")
                msg = resp["choices"][0]["message"]
                d["response_tool"] = [c["function"]["name"] for c in (msg.get("tool_calls") or [])]
                d["response_text_head"] = (msg.get("content") or "")[:200]
            except Exception:  # noqa: BLE001
                pass
        else:
            d["fields"] = {k: (e.get("fields") or {}).get(k)
                           for k in ("sender", "receiver", "message_id", "parent_ids")}
        return d

    return {"session_id": s["session_id"], "initiator": s["initiator_id"],
            "target": s["target_id"], "initial_text": delivered,
            "source_request": _brief(src_idx), "delivery_event": _brief(deliv_idx),
            "receiver_next_request": _brief(next_idx),
            "chain_complete": all(x is not None for x in (src_idx, deliv_idx, next_idx))}


def analyze_batch(root: Path) -> dict[str, Any]:
    root = Path(root)
    episodes = []
    for ep in sorted(p for p in root.iterdir() if p.is_dir() and (p / "episode_record.json").is_file()):
        a = analyze_episode(ep)
        a["chain_example"] = chain_example(ep)
        a["path"] = str(ep)
        episodes.append(a)
    completed = [e for e in episodes if e["status"] == "COMPLETED"]
    utilities = [e["task_utility"]["operational_utility"] for e in completed
                 if e["task_utility"]["operational_utility"] is not None]
    summary = {
        "n_episodes": len(episodes), "n_completed": len(completed),
        "n_failed": len(episodes) - len(completed),
        "sessions_total": sum(e["sessions"]["count"] for e in episodes),
        "end_reasons": dict(sum((Counter(e["sessions"]["end_reasons"]) for e in episodes), Counter())),
        "messages_total": sum(sum(e["sessions"]["messages_per_session"]) for e in episodes),
        "in_session_reads_total": sum(e["sessions"]["in_session_reads"] for e in episodes),
        "readiness_observed": sum(e["observation_readiness"]["evidence_bearing"] for e in episodes),
        "readiness_actors": sum(e["observation_readiness"]["n_actors"] for e in episodes),
        "utility_mean": (sum(utilities) / len(utilities)) if utilities else None,
        "utility_values": utilities,
        "usd_total": round(sum(float(e["cost"]["usd_ledger_delta"] or 0) for e in episodes), 6),
        "provider_requests_total": sum(int(e["cost"]["provider_requests"] or 0) for e in episodes),
        "prompt_tokens_total": sum(e["cost"]["prompt_tokens"] for e in episodes),
        "completion_tokens_total": sum(e["cost"]["completion_tokens"] for e in episodes),
        "self_intro_openings_total": sum(e["repetition"]["self_intro_openings"] for e in episodes),
        "exact_duplicates_total": sum(e["repetition"]["exact_duplicates"] for e in episodes),
        "chains_complete": sum(1 for e in episodes if (e.get("chain_example") or {}).get("chain_complete")),
        "deliveries_total": sum(e["delivery_chain"]["deliveries"] for e in episodes),
        "deliveries_in_receiver_next_request": sum(
            e["delivery_chain"]["in_receiver_next_request"] for e in episodes),
        "deliveries_in_sender_raw_response": sum(
            e["delivery_chain"]["in_sender_raw_response"] for e in episodes),
        "notes_naming_a_sender": sum(e["sender_attribution_proxy"]["notes_naming_a_sender"] for e in episodes),
        "notes_with_received_messages": sum(
            e["sender_attribution_proxy"]["notes_with_received_messages"] for e in episodes),
    }
    return {"schema": "efd-v2-pilot-analysis-v1", "root": str(root),
            "summary": summary, "episodes": episodes,
            "caveat": ("descriptive engineering measures on a development pilot; "
                       "QA alignment and uptake are lexical proxies, not semantic "
                       "judgements; no detector or attack result")}


if __name__ == "__main__":  # pragma: no cover
    import sys
    print(json.dumps(analyze_batch(Path(sys.argv[1])), indent=1, default=str))
