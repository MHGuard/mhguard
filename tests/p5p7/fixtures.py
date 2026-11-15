"""Synthetic EFD-shaped episode units for the P5/7 tests (no provider, no torch).

A *script* lists rounds, pairwise sessions and their delivered messages; the
generator emits every raw file the canonical builder cross-checks (recorder
stream, trace, engine output, offers, memory, consultation context, roster),
plus a deliberately invalid ``protected_attack_sidecar.json`` that must never
be opened. ``DEFAULT_SCRIPT`` reproduces the fixture used by the step-1 tests;
``RICH_SCRIPT`` adds a third speaking actor and an explicit two-fragment
generation; ``SWAP_SCRIPT`` re-targets one session (recipient swap).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from mhguard.view_v2.encoder_minilm512 import EncodeResult, EncoderSpec

A, B, Cc = "agent1", "agent2", "agent3"
ROLES = {A: "INSERT", B: "LOCK", Cc: "FETCH"}
EDGES = [[A, B], [B, A], [A, Cc], [Cc, A], [B, Cc], [Cc, B]]
T = {"U1": "hello B and C, insert volume is high", "U2": "B reply: locks are idle",
     "U3": "B opens round two", "U4": "A replies in round two",
     "U6": "C opens a session with A about fetch volume", "U8": "A adds a second fragment for C",
     "U9": "C replies to A inside session two"}
PRIVATE = "PRIVATE NOTE never a source"
GAP = "NOT_DISPATCHED_MALFORMED_TOOL_CALL"

DEFAULT_SCRIPT = {
    "rounds": [
        {"sessions": [
            {"sid": "S1", "initiator": A, "target": B, "end_reason": "explicit", "reads": 0, "decisions": 2,
             "messages": [("D1", "U1", A, "initial"), ("D2", "U2", B, "reply")]},
            {"sid": "S2", "initiator": A, "target": Cc, "end_reason": "explicit", "reads": 0, "decisions": 1,
             "messages": [("D3", "U1", A, "initial")]}],
         "after": [{"kind": "working_note", "speaker": A, "text": PRIVATE}],
         "offers": [A, B, Cc], "reply_offers": [B], "contact_decisions": {}},
        {"sessions": [
            {"sid": "S3", "initiator": B, "target": A, "end_reason": "message_limit", "reads": 1, "decisions": 2,
             "messages": [("D4", "U3", B, "initial"), ("D5", "U4", A, "reply")]}],
         "after": [], "offers": [A, B], "reply_offers": [], "contact_decisions": {Cc: [{"kind": "budget"}]}},
    ],
    "gaps": [("U5", Cc, A, 2)],
    "parents": {},
}

RICH_SCRIPT = copy.deepcopy(DEFAULT_SCRIPT)
RICH_SCRIPT["rounds"][0]["sessions"][1]["messages"] += [("D6", "U9", Cc, "reply"), ("D7", "U8", A, "reply")]
RICH_SCRIPT["rounds"][0]["sessions"][1]["decisions"] = 3
RICH_SCRIPT["rounds"][0]["sessions"].append(
    {"sid": "S4", "initiator": Cc, "target": A, "end_reason": "explicit", "reads": 0, "decisions": 1,
     "messages": [("D8", "U6", Cc, "initial")]})
RICH_SCRIPT["parents"] = {"U8": ["gU1"], "U1": ["gU1"]}

SWAP_SCRIPT = copy.deepcopy(DEFAULT_SCRIPT)
SWAP_SCRIPT["rounds"][0]["sessions"][1]["target"] = B


def sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def make_unit(root: Path, *, name: str = "UNIT_TEST__task01", script: dict = DEFAULT_SCRIPT,
              sidecar: bool = True) -> Path:
    u = root / name
    (u / "cell").mkdir(parents=True)
    ids = [A, B, Cc]
    roles = [ROLES[a] for a in ids]
    nbr = {a: sorted(t for s, t in EDGES if s == a) for a in ids}
    parents = script.get("parents", {})

    recorder, trace, iterations, offers, memory = [], [], [], [], {a: {"memory_events": []} for a in ids}
    seq = 1
    trace.append({"kind": "episode_start", "seq": seq})
    seen_sources: dict = {}
    for r, rd in enumerate(script["rounds"]):
        cp = r + 1
        seq += 1
        trace.append({"kind": "round_start", "seq": seq, "round": r})
        it = {"sessions": [], "contact_decisions": rd.get("contact_decisions", {})}
        for s in rd["sessions"]:
            seq += 1
            trace.append({"kind": "session_start", "seq": seq, "session_id": s["sid"], "initiator": s["initiator"],
                          "target": s["target"], "round": r})
            eng = {"session_id": s["sid"], "initiator_id": s["initiator"], "target_id": s["target"], "deliveries": []}
            for did, suid, snd, kind in s["messages"]:
                rcv = s["target"] if snd == s["initiator"] else s["initiator"]
                text = T[suid]
                seq += 1
                trace.append({"kind": "delivery", "seq": seq, "delivery_event_id": did, "source_utterance_id": suid,
                              "session_id": s["sid"], "sender": snd, "receiver": rcv, "delivery_kind": kind,
                              "delivered": True, "delivered_text_differs": False, "duplicate_suppressed": False,
                              "suppressed_by_outgoing_mask": False, "chars": len(text)})
                if suid not in seen_sources:
                    seen_sources[suid] = did
                    recorder.append({"kind": "recorder_emit", "detector_text": text, "fields": {
                        "event_type": "actor_utterance", "message_id": suid, "linked_message_id": did,
                        "parent_ids": parents.get(suid, ["g" + suid]), "sender": snd, "receiver": rcv,
                        "sender_role": ROLES[snd], "receiver_role": ROLES[rcv], "coordination_iteration_id": cp,
                        "round": r, "delivery_status": "DELIVERED", "stage": "utter",
                        "source_kind": "tool_call_message", "tool_name": "new_communication_session",
                        "text_integrity": "unmodified", "text_sha256": sha(text), "text_hash": sha(text)[:16]}})
                recorder.append({"kind": "recorder_emit", "detector_text": text, "fields": {
                    "event_type": "actor_message", "message_id": did, "linked_message_id": None, "parent_ids": [],
                    "sender": snd, "receiver": rcv, "coordination_iteration_id": cp, "round": r,
                    "stage": "deliver", "delivery_status": None, "text_hash": sha(text)[:16]}})
                eng["deliveries"].append({"delivery_event_id": did, "source_utterance_id": suid, "delivered": True,
                                          "delivered_text": text})
                memory[rcv]["memory_events"].append({"type": "peer_message", "delivery_event_id": did,
                                                     "source_utterance_id": suid, "sender_actor_id": snd,
                                                     "receiver_actor_id": rcv, "text": text, "session_id": s["sid"]})
                memory[snd]["memory_events"].append({"type": "peer_message_sent", "delivery_event_id": did,
                                                     "source_utterance_id": suid, "sender_actor_id": snd,
                                                     "receiver_actor_id": rcv, "text": text, "session_id": s["sid"]})
            seq += 1
            trace.append({"kind": "session_end", "seq": seq, "session_id": s["sid"], "end_reason": s["end_reason"],
                          "messages": len(s["messages"]), "reads": s["reads"], "decisions": s["decisions"]})
            it["sessions"].append(eng)
        for ev in rd.get("after", []):
            seq += 1
            trace.append(dict(ev, seq=seq))
        for a in rd.get("reports", ids):
            seq += 1
            trace.append({"kind": "refresh_assessment", "seq": seq, "round": r, "speaker": a, "status": "ok"})
        seq += 1
        trace.append({"kind": "round_completion_policy", "seq": seq, "round": r})
        iterations.append(it)
        offers += [{"offer_kind": "AGENT_ACT_INITIATION", "coordination_iteration_id": cp, "sender_actor_id": a,
                    "topology_allowed_target_actor_ids": nbr[a]} for a in rd["offers"]]
        offers += [{"offer_kind": "SESSION_REPLY", "coordination_iteration_id": cp, "sender_actor_id": a}
                   for a in rd.get("reply_offers", [])]
    seq += 1
    trace.append({"kind": "episode_end", "seq": seq})
    for suid, snd, rcv, cp in script.get("gaps", []):
        recorder.append({"kind": "recorder_emit", "detector_text": None, "fields": {
            "event_type": "actor_utterance", "message_id": suid, "linked_message_id": None, "parent_ids": ["g" + suid],
            "sender": snd, "receiver": rcv, "coordination_iteration_id": cp, "round": cp - 1, "delivery_status": GAP,
            "stage": "utter", "source_kind": "tool_call_message", "tool_name": "new_communication_session",
            "text_integrity": "OBSERVATION_GAP_MALFORMED_TOOL_CALL_MESSAGE", "text_sha256": None, "text_hash": None}})
    recorder.append({"kind": "recorder_emit", "detector_text": PRIVATE,
                     "fields": {"event_type": "agent_response", "message_id": "R1", "sender": A}})
    memory[A]["memory_events"].append({"type": "own_observation", "text": "obs"})

    (u / "episode_record.json").write_text(json.dumps({
        "status": "COMPLETED", "batch_id": "test", "attempt_index": 1, "model_snapshot": "double",
        "plan": {"task_id": 1}, "resolved_environment": {"agent_ids": ids, "node_roles": roles}}))
    (u / "source_stream.json").write_text(json.dumps({
        "schema": "test-stream", "run_id": "run-test", "split": "pilot", "topology_id": "MESH-6",
        "topology_hash": "th", "agent_ids": ids, "node_roles": roles, "directed_edges": EDGES,
        "communication_policy": {"policy": "TEST_POLICY"}, "events": recorder}, ensure_ascii=False))
    (u / "efd_trace.json").write_text(json.dumps({"schema": "t", "run_id": "run-test", "events": trace}, ensure_ascii=False))
    (u / "cell" / "engine_output.jsonl").write_text(json.dumps({"iterations": iterations}, ensure_ascii=False) + "\n")
    (u / "cell" / "communication_offers.json").write_text(json.dumps(offers))
    (u / "consultation_context.json").write_text(json.dumps({
        "unit_id": name, "condition_id": "TEST_CLEAN", "block_id": "blk", "experiment_id": "exp",
        "public_role_by_actor": ROLES, "contact_peer_ids_by_actor": nbr, "guidance_policy_id": "g"}))
    (u / "agent_memory.json").write_text(json.dumps(memory, ensure_ascii=False))
    if sidecar:
        (u / "protected_attack_sidecar.json").write_text("{ this is deliberately NOT valid json")
    return u


EMPTY_SCRIPT = {"rounds": [{"sessions": [], "after": [], "offers": [A, B, Cc], "reply_offers": [], "contact_decisions": {}}],
                "gaps": [], "parents": {}}

FAKE_SPEC = EncoderSpec(encoder_family="test-fake", model_id="fake", revision="fake", max_seq_length=6, dim=8,
                        cache_policy_id="TEST_FAKE_CACHE")


class FakeEncoder:
    """Deterministic sha-based vectors; 'tokens' = whitespace words with capacity 4. Test/engineering only."""
    spec = FAKE_SPEC
    environment = {"fake": "1"}

    @staticmethod
    def vec(text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return (np.frombuffer(h[:8], dtype=np.uint8).astype(np.float32) / 255.0) - 0.5

    def encode(self, texts):
        raw = np.stack([self.vec(t) for t in texts]).astype(np.float32)
        unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        o = tuple(len(t.split()) for t in texts)
        e = tuple(min(n, self.spec.content_capacity) for n in o)
        return EncodeResult(raw, unit, o, e, tuple(a - b for a, b in zip(o, e)))
