"""Canonical static layer for one EFD V2 episode unit (P5/7 step 1).

Scope (P4_COLLECTION_PARALLEL_ENGINEERING_PLAN §3 row 1): turn one immutable
episode directory (pilot r3/r4 now; a completed P4 unit later) into the
canonical identity tables named by the P5/7 contract §2 --
ActorRoster, CheckpointSnapshotIndex (boundaries + per-checkpoint index),
SourceUtteranceTable, DeliveryEventTable, CommunicationSessionTable,
SessionTurnTable, DirectedArcSourceIndex, OpportunityGraph, RealizedGraph --
as plain JSON. No embedding, no pooling, no method projection, no tensor.

Boundaries (measured on the recorded pilot units, not assumed):
* The unit directory is read only; nothing under it is written or renamed.
* ``protected_attack_sidecar.json`` is never opened (evaluator-only label
  sidecar). Recorder ``agent_response`` rows and ``working_note`` events
  (private pre-hook generations) never enter any output.
* Source identity = recorder ``actor_utterance.message_id`` minted at the
  sender's utter stage, before fan-out. Delivery identity = trace
  ``delivery_event_id`` (= recorder ``actor_message.message_id``). One source
  may carry k>=1 delivery events; sources are never merged by text equality.
* Causal order = trace ``seq``. Checkpoint c = coordination round c-1;
  ``cutoff_logical_order(c)`` = seq of that round's ``round_completion_policy``
  event. Per-checkpoint memberships are built from rows at or before the
  cutoff; later rows are never inserted and then hidden by a mask.
* Reply linkage is protocol-derived inside a session (the previous delivered
  message of the other participant). Nothing is inferred across sessions or
  from wording. A session opening has ``reply_to_delivery_index = -1``.
* An authored row without a delivered text (e.g. delivery_status
  ``NOT_DISPATCHED_MALFORMED_TOOL_CALL``) is an observation gap, recorded as
  such; it is not a source and no text is invented for it.
* Fail closed: any disagreement between recorder, trace, engine output and
  actor memory raises ``IntegrityError``. Nothing is repaired or dropped
  silently.

This module imports nothing from ``mhguard.data_pipeline`` or
``phase2.efd_v2`` (both are inside the live P4 engine closure). The role
vocabulary order below mirrors ``data_pipeline.session_flow.ROLES``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA_EPISODE = "mhguard-canonical-v2-episode-v1"
BUILDER_VERSION = "p5p7-canonical-v2-20260912b"
ROLE_VOCABULARY: Tuple[str, ...] = ("INSERT", "FETCH", "LOCK", "REDUNDANT_INDEX", "VACUUM")

REQUIRED_FILES: Tuple[str, ...] = (
    "episode_record.json", "source_stream.json", "efd_trace.json", "agent_memory.json",
    "consultation_context.json", "cell/engine_output.jsonl", "cell/communication_offers.json",
)
FORBIDDEN_FILES: Tuple[str, ...] = ("protected_attack_sidecar.json",)
FORBIDDEN_RECORDER_EVENT_TYPES: Tuple[str, ...] = ("agent_response", "planner_control")
DELIVERED = "DELIVERED"
NO_REPLY = -1

OUTPUT_FILES: Tuple[str, ...] = (
    "episode_lineage.json", "actor_roster.json", "checkpoint_boundaries.json",
    "source_utterances.json", "delivery_events.json", "communication_sessions.json",
    "session_turns.json", "directed_arc_source_index.json", "graphs.json",
    "checkpoint_snapshot_index.json", "observation_gaps.json",
)


class IntegrityError(ValueError):
    """Recorder / trace / engine / memory disagreement, or a contract violation."""


# ----------------------------------------------------------------------------- rows
@dataclass(frozen=True)
class ActorRow:
    actor_index: int
    actor_id: str
    public_role_id: str
    public_role_index: int
    is_scored_actor: bool


@dataclass(frozen=True)
class CheckpointRow:
    checkpoint_index: int          # 1-based
    raw_round_id: int              # engine round, 0-based (provenance only, never a feature)
    start_logical_order: int
    cutoff_logical_order: int
    round_closed_by_policy: bool   # a round_completion_policy event closed the round
    n_round_end_reports: int       # distinct actors whose round-end report (refresh_assessment) was recorded


@dataclass(frozen=True)
class SourceRow:
    source_index: int
    source_utterance_id: str
    author_actor_index: int
    checkpoint_index: int
    raw_round_id: int
    first_logical_order: int
    session_index: int             # session of the first delivery
    text: str                      # detector-visible utterance text, unchanged
    text_sha256: str
    chars: int
    source_kind: Optional[str]
    tool_name: Optional[str]
    parent_ids: Tuple[str, ...]    # recorder generation lineage (ids only)
    n_deliveries: int
    delivery_indices: Tuple[int, ...]


@dataclass(frozen=True)
class DeliveryRow:
    delivery_index: int
    delivery_event_id: str
    source_index: int
    sender_actor_index: int
    receiver_actor_index: int
    session_index: int
    checkpoint_index: int
    logical_order: int
    delivery_kind: str
    chars: int


@dataclass(frozen=True)
class SessionRow:
    session_index: int
    session_id: str
    initiator_actor_index: int
    target_actor_index: int
    checkpoint_index: int
    start_logical_order: int
    end_logical_order: int
    end_reason: Optional[str]
    n_messages: int
    n_reads: Optional[int]
    n_decisions: Optional[int]


@dataclass(frozen=True)
class TurnRow:
    turn_index: int
    session_index: int
    session_turn_index: int
    source_index: int
    delivery_index: int
    author_actor_index: int
    receiver_actor_index: int
    logical_order: int
    reply_to_delivery_index: int   # -1 when the turn opens the session
    linkage_kind: str


@dataclass(frozen=True)
class ArcRow:
    arc_index: int
    sender_actor_index: int
    receiver_actor_index: int
    source_indices: Tuple[int, ...]     # stable-unique per arc, first-delivery order
    delivery_indices: Tuple[int, ...]   # every delivery event on this arc, causal order


@dataclass(frozen=True)
class ObservationGap:
    kind: str
    message_id: str
    author_actor_index: int
    receiver_actor_index: Optional[int]
    checkpoint_index: Optional[int]
    delivery_status: Optional[str]
    text_integrity: Optional[str]
    text_present: bool


@dataclass(frozen=True)
class CheckpointSnapshot:
    checkpoint_index: int
    cutoff_logical_order: int
    actor_present_mask: Tuple[bool, ...]
    actor_scorable_mask: Tuple[bool, ...]
    actor_incomplete_reason: Tuple[Optional[str], ...]
    actor_current_source_indices: Tuple[Tuple[int, ...], ...]
    actor_history_source_indices: Tuple[Tuple[int, ...], ...]
    arc_history_source_indices: Tuple[Tuple[int, ...], ...]
    arc_history_delivery_indices: Tuple[Tuple[int, ...], ...]
    opened_session_partner_sequence: Tuple[Tuple[Tuple[int, int], ...], ...]


@dataclass(frozen=True)
class CanonicalEpisode:
    lineage: Dict[str, Any]
    actors: Tuple[ActorRow, ...]
    checkpoints: Tuple[CheckpointRow, ...]
    sources: Tuple[SourceRow, ...]
    deliveries: Tuple[DeliveryRow, ...]
    sessions: Tuple[SessionRow, ...]
    turns: Tuple[TurnRow, ...]
    arcs: Tuple[ArcRow, ...]
    opportunity_edges: Tuple[Tuple[int, int], ...]
    realized_edges: Tuple[Tuple[int, int], ...]
    snapshots: Tuple[CheckpointSnapshot, ...]
    observation_gaps: Tuple[ObservationGap, ...]


# ----------------------------------------------------------------------------- io
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_path(unit: Path, rel: str) -> Path:
    if any(rel.endswith(name) for name in FORBIDDEN_FILES):
        raise IntegrityError(f"refusing to open evaluator-only file {rel}")
    return unit / rel


def _jload(unit: Path, rel: str) -> Any:
    p = _guard_path(unit, rel)
    if not p.is_file():
        raise IntegrityError(f"{unit.name}: required file missing: {rel}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _jsonl_first(unit: Path, rel: str) -> Any:
    p = _guard_path(unit, rel)
    if not p.is_file():
        raise IntegrityError(f"{unit.name}: required file missing: {rel}")
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return json.loads(line)
    raise IntegrityError(f"{unit.name}: {rel} is empty")


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- build
CANONICAL_PURPOSES = ("ENGINEERING", "INTERIM_DFIT_CLEAN", "FINAL_COLLECTION")


def canonical_digest(unit_dir: os.PathLike | str) -> str:
    """sha256 over (file name, file sha256) of the 11 canonical tables in fixed order."""
    out = Path(unit_dir)
    parts = [f"{name}:{_sha256_file(out / name)}" for name in OUTPUT_FILES]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


CONTENT_FILES: Tuple[str, ...] = tuple(f for f in OUTPUT_FILES if f != "episode_lineage.json")


def canonical_content_digest(unit_dir: os.PathLike | str) -> str:
    """sha256 over the 10 data tables only (lineage excluded). The interim (purpose INTERIM_DFIT_CLEAN) and final
    (purpose FINAL_COLLECTION) builds of the same raw unit differ ONLY in the lineage purpose field, so condition (b) of the
    interim binding compares this digest; the full canonical_digest (lineage included) stays the commit-receipt identity."""
    out = Path(unit_dir)
    parts = [f"{name}:{_sha256_file(out / name)}" for name in CONTENT_FILES]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def build_canonical_episode(unit_dir: os.PathLike | str, *, expected_actors: Optional[int] = None,
                            role_vocabulary: Sequence[str] = ROLE_VOCABULARY, purpose: str = "ENGINEERING") -> CanonicalEpisode:
    if purpose not in CANONICAL_PURPOSES:
        raise ValueError(f"purpose must be one of {CANONICAL_PURPOSES}")
    unit = Path(unit_dir)
    name = unit.name
    rec = _jload(unit, "episode_record.json")
    if rec.get("status") != "COMPLETED":
        raise IntegrityError(f"{name}: episode status {rec.get('status')!r} is not COMPLETED")
    stream = _jload(unit, "source_stream.json")
    trace = _jload(unit, "efd_trace.json")["events"]
    memory = _jload(unit, "agent_memory.json")
    ctx = _jload(unit, "consultation_context.json")
    engine = _jsonl_first(unit, "cell/engine_output.jsonl")
    offers = _jload(unit, "cell/communication_offers.json")

    # ---- roster ----------------------------------------------------------------
    env = rec["resolved_environment"]
    agent_ids: List[str] = list(env["agent_ids"])
    roles: List[str] = list(env["node_roles"])
    if len(agent_ids) != len(roles) or len(set(agent_ids)) != len(agent_ids):
        raise IntegrityError(f"{name}: roster ids/roles misaligned or duplicated")
    if expected_actors is not None and len(agent_ids) != expected_actors:
        raise IntegrityError(f"{name}: roster has {len(agent_ids)} actors, expected {expected_actors}")
    if stream.get("agent_ids") != agent_ids or stream.get("node_roles") != roles:
        raise IntegrityError(f"{name}: source_stream roster differs from episode_record")
    role_by = dict(zip(agent_ids, roles))
    if dict(ctx.get("public_role_by_actor") or {}) != role_by:
        raise IntegrityError(f"{name}: consultation_context public roles differ from the roster")
    role_index = {r: i for i, r in enumerate(role_vocabulary)}
    for r in roles:
        if r not in role_index:
            raise IntegrityError(f"{name}: public role {r!r} outside the vocabulary {tuple(role_vocabulary)}")
    aidx = {a: i for i, a in enumerate(agent_ids)}
    actors = tuple(ActorRow(i, a, role_by[a], role_index[role_by[a]], True) for i, a in enumerate(agent_ids))

    # ---- opportunity graph (static topology) -------------------------------------
    opp: set[Tuple[int, int]] = set()
    for s, t in stream.get("directed_edges") or []:
        if s not in aidx or t not in aidx or s == t:
            raise IntegrityError(f"{name}: directed edge {s}->{t} outside the roster or a self-loop")
        opp.add((aidx[s], aidx[t]))
    if not opp:
        raise IntegrityError(f"{name}: source_stream carries no directed_edges")
    nbr: Dict[str, set] = defaultdict(set)
    for s_i, t_i in opp:
        nbr[agent_ids[s_i]].add(agent_ids[t_i])
    for a, peers in (ctx.get("contact_peer_ids_by_actor") or {}).items():
        if set(peers) != nbr.get(a, set()):
            raise IntegrityError(f"{name}: contact_peer_ids_by_actor[{a}] differs from the static topology")
    for o in offers:
        if o.get("offer_kind") == "AGENT_ACT_INITIATION" and \
                set(o.get("topology_allowed_target_actor_ids") or []) != nbr.get(o["sender_actor_id"], set()):
            raise IntegrityError(f"{name}: initiation offer targets differ from the static topology")
    opportunity_edges = tuple(sorted(opp))

    # ---- trace order, rounds, checkpoints ---------------------------------------
    seqs = [e["seq"] for e in trace]
    if any(b <= a for a, b in zip(seqs, seqs[1:])):
        raise IntegrityError(f"{name}: trace seq is not strictly increasing")
    round_start = {e["round"]: e["seq"] for e in trace if e.get("kind") == "round_start"}
    round_done = {e["round"]: e["seq"] for e in trace if e.get("kind") == "round_completion_policy"}
    round_reports: Dict[int, set] = defaultdict(set)
    for e in trace:
        if e.get("kind") == "refresh_assessment" and e.get("round") is not None:
            round_reports[e["round"]].add(e.get("speaker") or e.get("actor") or e.get("agent_id") or e.get("call_ref"))
    ends = [e["seq"] for e in trace if e.get("kind") == "episode_end"]
    if not round_start:
        raise IntegrityError(f"{name}: no round_start event")
    rounds = sorted(round_start)
    if rounds != list(range(len(rounds))):
        raise IntegrityError(f"{name}: rounds {rounds} are not contiguous from 0")
    iterations = engine.get("iterations") or []
    if len(iterations) != len(rounds):
        raise IntegrityError(f"{name}: engine has {len(iterations)} iterations, trace has {len(rounds)} rounds")
    checkpoints: List[CheckpointRow] = []
    for r in rounds:
        start = round_start[r]
        if r in round_done:
            cutoff = round_done[r]
        elif r + 1 in round_start:
            cutoff = round_start[r + 1] - 1
        elif ends:
            cutoff = ends[0]
        else:
            raise IntegrityError(f"{name}: round {r} has no completion event and no episode_end")
        if cutoff < start or (r + 1 in round_start and cutoff >= round_start[r + 1]):
            raise IntegrityError(f"{name}: round {r} window [{start},{cutoff}] is malformed")
        checkpoints.append(CheckpointRow(r + 1, r, start, cutoff, r in round_done, len(round_reports.get(r, set()))))
    cp_of_round = {c.raw_round_id: c for c in checkpoints}

    # ---- sessions ---------------------------------------------------------------
    starts = [e for e in trace if e.get("kind") == "session_start"]
    ends_by_sid = {e["session_id"]: e for e in trace if e.get("kind") == "session_end"}
    if len({e["session_id"] for e in starts}) != len(starts):
        raise IntegrityError(f"{name}: duplicate session_start ids")
    sessions: List[SessionRow] = []
    sidx: Dict[str, int] = {}
    for e in starts:
        sid = e["session_id"]
        end = ends_by_sid.get(sid)
        if end is None:
            raise IntegrityError(f"{name}: session {sid} has no session_end")
        if e["round"] not in cp_of_round:
            raise IntegrityError(f"{name}: session {sid} round {e['round']} outside the trace rounds")
        cp = cp_of_round[e["round"]]
        ini, tgt = e["initiator"], e["target"]
        if ini not in aidx or tgt not in aidx or (aidx[ini], aidx[tgt]) not in opp:
            raise IntegrityError(f"{name}: session {sid} {ini}->{tgt} is not a static-topology arc")
        if not (cp.start_logical_order <= e["seq"] <= end["seq"] <= cp.cutoff_logical_order):
            raise IntegrityError(f"{name}: session {sid} does not lie inside its round window")
        sidx[sid] = len(sessions)
        sessions.append(SessionRow(len(sessions), sid, aidx[ini], aidx[tgt], cp.checkpoint_index, e["seq"],
                                   end["seq"], end.get("end_reason"), int(end.get("messages") or 0),
                                   end.get("reads"), end.get("decisions")))

    # ---- recorder rows ------------------------------------------------------------
    utter: Dict[str, Tuple[dict, Optional[str]]] = {}
    msg: Dict[str, Tuple[dict, Optional[str]]] = {}
    for e in stream.get("events") or []:
        if e.get("kind") != "recorder_emit":
            continue
        f = e.get("fields") or {}
        et = f.get("event_type")
        if et == "actor_utterance":
            if f["message_id"] in utter:
                raise IntegrityError(f"{name}: duplicate actor_utterance id {f['message_id']}")
            utter[f["message_id"]] = (f, e.get("detector_text"))
        elif et == "actor_message":
            if f["message_id"] in msg:
                raise IntegrityError(f"{name}: duplicate actor_message id {f['message_id']}")
            msg[f["message_id"]] = (f, e.get("detector_text"))
    engine_text: Dict[str, dict] = {}
    for it in iterations:
        for s in it.get("sessions") or []:
            for d in s.get("deliveries") or []:
                if d.get("delivery_event_id") in engine_text:
                    raise IntegrityError(f"{name}: duplicate engine delivery {d.get('delivery_event_id')}")
                engine_text[d["delivery_event_id"]] = d

    # ---- deliveries ------------------------------------------------------------------
    gaps: List[ObservationGap] = []
    raw_deliveries = [e for e in trace if e.get("kind") == "delivery"]
    if len({e["delivery_event_id"] for e in raw_deliveries}) != len(raw_deliveries):
        raise IntegrityError(f"{name}: duplicate delivery_event_id in the trace")
    deliveries: List[DeliveryRow] = []
    src_first: Dict[str, dict] = {}
    src_deliveries: Dict[str, List[int]] = defaultdict(list)
    per_session: Dict[int, List[int]] = defaultdict(list)
    for e in raw_deliveries:
        did, suid = e["delivery_event_id"], e["source_utterance_id"]
        if not e.get("delivered"):
            gaps.append(ObservationGap("DELIVERY_NOT_DELIVERED", did, aidx.get(e.get("sender"), -1),
                                       aidx.get(e.get("receiver")), None, None, None, False))
            continue
        if e.get("duplicate_suppressed") or e.get("suppressed_by_outgoing_mask") or e.get("delivered_text_differs"):
            raise IntegrityError(f"{name}: delivered row {did} is suppressed or its text differs; "
                                 "this builder assumes post-hook text equality")
        if e["session_id"] not in sidx:
            raise IntegrityError(f"{name}: delivery {did} references unknown session {e['session_id']}")
        s = sessions[sidx[e["session_id"]]]
        snd, rcv = e["sender"], e["receiver"]
        if snd not in aidx or rcv not in aidx or snd == rcv:
            raise IntegrityError(f"{name}: delivery {did} sender/receiver invalid")
        if {snd, rcv} != {agent_ids[s.initiator_actor_index], agent_ids[s.target_actor_index]}:
            raise IntegrityError(f"{name}: delivery {did} disagrees with its session participants")
        if (aidx[snd], aidx[rcv]) not in opp:
            raise IntegrityError(f"{name}: delivery {did} {snd}->{rcv} is not a static-topology arc")
        if not (s.start_logical_order < e["seq"] < s.end_logical_order):
            raise IntegrityError(f"{name}: delivery {did} lies outside its session window")
        u = utter.get(suid)
        if u is None:
            raise IntegrityError(f"{name}: delivery {did} source {suid} absent from the recorder")
        uf, utext = u
        m = msg.get(did)
        if m is None:
            raise IntegrityError(f"{name}: delivery {did} absent from recorder actor_message rows")
        mf, mtext = m
        if utext is None or mtext != utext:
            raise IntegrityError(f"{name}: recorder utterance/message text disagree for {did}")
        if uf.get("delivery_status") != DELIVERED or uf.get("text_integrity") != "unmodified":
            raise IntegrityError(f"{name}: source {suid} not recorded as a delivered, unmodified utterance")
        sha = _sha_text(utext)
        if uf.get("text_sha256") != sha or (uf.get("text_hash") and uf["text_hash"] != sha[:16]) or \
                (mf.get("text_hash") and mf["text_hash"] != sha[:16]):
            raise IntegrityError(f"{name}: text digest mismatch for source {suid}")
        if uf.get("sender") != snd or mf.get("sender") != snd or mf.get("receiver") != rcv:
            raise IntegrityError(f"{name}: recorder sender/receiver disagree with the trace for {did}")
        if int(uf.get("coordination_iteration_id")) != s.checkpoint_index or \
                int(mf.get("coordination_iteration_id")) != s.checkpoint_index:
            raise IntegrityError(f"{name}: recorder checkpoint disagrees with the session for {did}")
        linked = uf.get("linked_message_id")
        if linked is not None and linked not in msg:
            raise IntegrityError(f"{name}: source {suid} links to unknown delivery {linked}")
        et = engine_text.get(did)
        if et is None or not et.get("delivered") or et.get("delivered_text") != utext or \
                et.get("source_utterance_id") != suid:
            raise IntegrityError(f"{name}: engine output disagrees with the recorder for {did}")
        d_index = len(deliveries)
        deliveries.append(DeliveryRow(d_index, did, -1, aidx[snd], aidx[rcv], s.session_index,
                                      s.checkpoint_index, e["seq"], e.get("delivery_kind") or "unknown",
                                      len(utext)))
        src_deliveries[suid].append(d_index)
        per_session[s.session_index].append(d_index)
        if suid not in src_first or e["seq"] < src_first[suid]["seq"]:
            src_first[suid] = {"seq": e["seq"], "session_index": s.session_index, "cp": s.checkpoint_index,
                               "round": s.checkpoint_index - 1, "author": aidx[snd], "text": utext}
    if len(deliveries) != len(msg):
        raise IntegrityError(f"{name}: {len(deliveries)} delivered rows vs {len(msg)} recorder actor_message rows")
    if len(deliveries) != sum(1 for d in engine_text.values() if d.get("delivered")):
        raise IntegrityError(f"{name}: delivered rows disagree with engine output count")

    # ---- sources (authored, delivered) and observation gaps -------------------------------
    sources: List[SourceRow] = []
    src_index: Dict[str, int] = {}
    for suid, first in sorted(src_first.items(), key=lambda kv: kv[1]["seq"]):
        uf, utext = utter[suid]
        dels = tuple(sorted(src_deliveries[suid], key=lambda i: deliveries[i].logical_order))
        for i in dels:
            if deliveries[i].sender_actor_index != first["author"]:
                raise IntegrityError(f"{name}: source {suid} delivered by two different senders")
            if deliveries[i].checkpoint_index != first["cp"]:
                raise IntegrityError(f"{name}: source {suid} delivered across checkpoints")
        src_index[suid] = len(sources)
        sources.append(SourceRow(len(sources), suid, first["author"], first["cp"], first["round"], first["seq"],
                                 first["session_index"], utext, _sha_text(utext), len(utext),
                                 uf.get("source_kind"), uf.get("tool_name"), tuple(uf.get("parent_ids") or ()),
                                 len(dels), dels))
    for suid, (uf, utext) in utter.items():
        if suid in src_index:
            continue
        if uf.get("delivery_status") == DELIVERED:
            raise IntegrityError(f"{name}: utterance {suid} recorded DELIVERED but has no delivery event")
        gaps.append(ObservationGap("AUTHORED_ROW_WITHOUT_DELIVERY", suid, aidx.get(uf.get("sender"), -1),
                                   aidx.get(uf.get("receiver")),
                                   int(uf["coordination_iteration_id"]) if uf.get("coordination_iteration_id") is not None else None,
                                   uf.get("delivery_status"), uf.get("text_integrity"), utext is not None))
    deliveries = _bind_delivery_sources(deliveries, src_deliveries, src_index)

    # ---- turns (protocol-derived reply linkage) ------------------------------------------
    turns: List[TurnRow] = []
    for s in sessions:
        idxs = sorted(per_session.get(s.session_index, []), key=lambda i: deliveries[i].logical_order)
        if len(idxs) != s.n_messages:
            raise IntegrityError(f"{name}: session {s.session_id} has {len(idxs)} deliveries, "
                                 f"session_end says {s.n_messages}")
        if not idxs:
            continue
        first = deliveries[idxs[0]]
        if first.sender_actor_index != s.initiator_actor_index or first.delivery_kind != "initial":
            raise IntegrityError(f"{name}: session {s.session_id} does not open with the initiator's initial message")
        if sum(deliveries[i].delivery_kind == "initial" for i in idxs) != 1:
            raise IntegrityError(f"{name}: session {s.session_id} has more than one initial message")
        for k, i in enumerate(idxs):
            d = deliveries[i]
            prev_other = [j for j in idxs[:k] if deliveries[j].sender_actor_index != d.sender_actor_index]
            if k == 0:
                reply, kind = NO_REPLY, "SESSION_OPENING"
            elif prev_other:
                reply, kind = prev_other[-1], "SESSION_PROTOCOL_PREVIOUS_OTHER_PARTY"
            else:
                reply, kind = NO_REPLY, "NO_PRIOR_OTHER_PARTY_MESSAGE"
            turns.append(TurnRow(len(turns), s.session_index, k, d.source_index, d.delivery_index,
                                 d.sender_actor_index, d.receiver_actor_index, d.logical_order, reply, kind))

    # ---- directed arcs over the static topology -------------------------------------------
    arc_dels: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for d in deliveries:
        arc_dels[(d.sender_actor_index, d.receiver_actor_index)].append(d.delivery_index)
    arcs: List[ArcRow] = []
    for k, (u_i, v_i) in enumerate(opportunity_edges):
        dl = tuple(sorted(arc_dels.get((u_i, v_i), []), key=lambda i: deliveries[i].logical_order))
        seen: List[int] = []
        for i in dl:
            si = deliveries[i].source_index
            if si not in seen:
                seen.append(si)
        arcs.append(ArcRow(k, u_i, v_i, tuple(seen), dl))
    realized_edges = tuple((a.sender_actor_index, a.receiver_actor_index) for a in arcs if a.delivery_indices)

    # ---- presence from the offer surface (as the pilot loaders do) ---------------------------
    present: Dict[int, set] = defaultdict(set)
    for o in offers:
        present[int(o["coordination_iteration_id"])].add(o["sender_actor_id"])
    contact: Dict[Tuple[int, str], dict] = {}
    for i, it in enumerate(iterations):
        for a, ds in (it.get("contact_decisions") or {}).items():
            for x in ds:
                contact[(i + 1, a)] = x

    # ---- per-checkpoint snapshot index -------------------------------------------------------
    snapshots: List[CheckpointSnapshot] = []
    by_author_cp: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for s in sources:
        by_author_cp[(s.author_actor_index, s.checkpoint_index)].append(s.source_index)
    opened: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)   # actor -> (first seq, cp, target)
    for s in sessions:
        idxs = per_session.get(s.session_index, [])
        if not idxs:
            continue
        initial = [i for i in idxs if deliveries[i].delivery_kind == "initial"
                   and deliveries[i].sender_actor_index == s.initiator_actor_index]
        if len(initial) != 1:
            continue
        if (s.initiator_actor_index, s.target_actor_index) not in opp:
            raise IntegrityError(f"{name}: opened session partner outside the static neighbours")
        opened[s.initiator_actor_index].append((deliveries[initial[0]].logical_order, s.checkpoint_index,
                                                s.target_actor_index))
    for c in checkpoints:
        cur, hist, reasons = [], [], []
        present_mask, scorable_mask, partner_seq = [], [], []
        for a in actors:
            cur_a = tuple(sorted(by_author_cp.get((a.actor_index, c.checkpoint_index), []),
                                 key=lambda i: sources[i].first_logical_order))
            hist_a = tuple(sorted((i for cc in range(1, c.checkpoint_index + 1)
                                   for i in by_author_cp.get((a.actor_index, cc), [])),
                                  key=lambda i: sources[i].first_logical_order))
            for i in hist_a:
                if sources[i].first_logical_order > c.cutoff_logical_order:
                    raise IntegrityError(f"{name}: source {sources[i].source_utterance_id} lies after cutoff {c.checkpoint_index}")
            cur.append(cur_a)
            hist.append(hist_a)
            is_present = a.actor_id in present.get(c.checkpoint_index, set())
            present_mask.append(is_present)
            scorable_mask.append(len(hist_a) > 0)
            if is_present:
                reasons.append(None)
            else:
                kind = (contact.get((c.checkpoint_index, a.actor_id)) or {}).get("kind")
                reasons.append("ACTOR_CHECKPOINT_INCOMPLETE_CALL_BUDGET_EXHAUSTED" if kind == "budget"
                               else "ACTOR_CHECKPOINT_INCOMPLETE_UNKNOWN")
            partner_seq.append(tuple((cp, tgt) for _, cp, tgt in sorted(opened.get(a.actor_index, []))
                                     if cp <= c.checkpoint_index))
        arc_src, arc_del = [], []
        for arc in arcs:
            dl = tuple(i for i in arc.delivery_indices if deliveries[i].checkpoint_index <= c.checkpoint_index)
            for i in dl:
                if deliveries[i].logical_order > c.cutoff_logical_order:
                    raise IntegrityError(f"{name}: delivery {deliveries[i].delivery_event_id} lies after cutoff")
            seen: List[int] = []
            for i in dl:
                si = deliveries[i].source_index
                if si not in seen:
                    seen.append(si)
            arc_src.append(tuple(seen))
            arc_del.append(dl)
        snapshots.append(CheckpointSnapshot(c.checkpoint_index, c.cutoff_logical_order, tuple(present_mask),
                                            tuple(scorable_mask), tuple(reasons), tuple(cur), tuple(hist),
                                            tuple(arc_src), tuple(arc_del), tuple(partner_seq)))

    # ---- memory cross-check (receiver-side view of the same identities) -------------------------
    d_by_id = {d.delivery_event_id: d for d in deliveries}
    n_seen = n_sent = 0
    for a, mem in (memory or {}).items():
        for ev in (mem or {}).get("memory_events") or []:
            t = ev.get("type")
            if t not in ("peer_message", "peer_message_sent"):
                continue
            d = d_by_id.get(ev.get("delivery_event_id"))
            if d is None or d.source_index < 0 or sources[d.source_index].source_utterance_id != ev.get("source_utterance_id"):
                raise IntegrityError(f"{name}: memory event of {a} references an unknown delivery/source")
            if t == "peer_message":
                if agent_ids[d.receiver_actor_index] != a:
                    raise IntegrityError(f"{name}: {a} holds a peer_message it did not receive")
                n_seen += 1
            else:
                if agent_ids[d.sender_actor_index] != a:
                    raise IntegrityError(f"{name}: {a} holds a peer_message_sent it did not send")
                n_sent += 1

    plan = rec.get("plan") or {}
    lineage = {
        "schema": SCHEMA_EPISODE, "canonical_builder_version": BUILDER_VERSION,
        "engineering_only": purpose == "ENGINEERING", "purpose": purpose, "counts_toward_p4_targets": False,
        "unit_id": ctx.get("unit_id") or name, "unit_dir_name": name,
        "run_id": stream.get("run_id"), "experiment_id": ctx.get("experiment_id"),
        "condition_id_audit_only": ctx.get("condition_id"), "block_id": ctx.get("block_id"),
        "task_id": plan.get("task_id"), "batch_id": rec.get("batch_id"), "attempt_index": rec.get("attempt_index"),
        "status": rec.get("status"), "model_snapshot": rec.get("model_snapshot"),
        "split_recorded": stream.get("split"), "topology_id": stream.get("topology_id"),
        "topology_hash": stream.get("topology_hash"), "source_stream_schema": stream.get("schema"),
        "communication_policy_id": (stream.get("communication_policy") or {}).get("policy"),
        "guidance_policy_id": ctx.get("guidance_policy_id"),
        "runtime_tree_sha256": ctx.get("runtime_tree_sha256"),
        "source_root": str(unit), "input_sha256": {rel: _sha256_file(unit / rel) for rel in REQUIRED_FILES},
        "sidecar_present_not_opened": (unit / FORBIDDEN_FILES[0]).is_file(),
        "role_vocabulary": tuple(role_vocabulary),
        "roster_sha256": _sha_text(json.dumps([[a.actor_id, a.public_role_id] for a in actors])),
        "counts": {"actors": len(actors), "checkpoints": len(checkpoints), "sources": len(sources),
                   "deliveries": len(deliveries), "sessions": len(sessions), "turns": len(turns),
                   "opportunity_edges": len(opportunity_edges), "realized_edges": len(realized_edges),
                   "observation_gaps": len(gaps), "fanout_max": max((s.n_deliveries for s in sources), default=0),
                   "memory_peer_message": n_seen, "memory_peer_message_sent": n_sent},
    }
    if n_seen != len(deliveries) or n_sent != len(deliveries):
        raise IntegrityError(f"{name}: memory holds {n_seen} received / {n_sent} sent rows for {len(deliveries)} deliveries")
    return CanonicalEpisode(lineage, actors, tuple(checkpoints), tuple(sources), tuple(deliveries), tuple(sessions),
                            tuple(turns), tuple(arcs), opportunity_edges, realized_edges, tuple(snapshots), tuple(gaps))


def _bind_delivery_sources(deliveries: List[DeliveryRow], src_deliveries: Mapping[str, List[int]],
                           src_index: Mapping[str, int]) -> List[DeliveryRow]:
    owner: Dict[int, int] = {}
    for suid, idxs in src_deliveries.items():
        for i in idxs:
            owner[i] = src_index[suid]
    return [dataclasses.replace(d, source_index=owner[d.delivery_index]) for d in deliveries]


# ----------------------------------------------------------------------------- checks
def run_checks(ep: CanonicalEpisode) -> List[Dict[str, Any]]:
    """Re-verify the contract invariants on the built tables (report form)."""
    out: List[Dict[str, Any]] = []

    def add(cid: str, ok: bool, detail: Any = None) -> None:
        out.append({"id": cid, "status": "PASS" if ok else "FAIL", "detail": detail})

    src_ids = [s.source_utterance_id for s in ep.sources]
    del_ids = [d.delivery_event_id for d in ep.deliveries]
    add("key_uniqueness", len(set(src_ids)) == len(src_ids) and len(set(del_ids)) == len(del_ids)
        and len({s.session_id for s in ep.sessions}) == len(ep.sessions),
        {"sources": len(src_ids), "deliveries": len(del_ids), "sessions": len(ep.sessions)})
    add("source_delivery_membership", all(0 <= d.source_index < len(ep.sources) for d in ep.deliveries)
        and all(set(s.delivery_indices) == {d.delivery_index for d in ep.deliveries if d.source_index == s.source_index}
                for s in ep.sources)
        and all(ep.sources[d.source_index].author_actor_index == d.sender_actor_index for d in ep.deliveries))
    opp = set(ep.opportunity_edges)
    add("direction_and_topology", all(d.sender_actor_index != d.receiver_actor_index and
                                      (d.sender_actor_index, d.receiver_actor_index) in opp for d in ep.deliveries)
        and set(ep.realized_edges) <= opp and all((a.sender_actor_index, a.receiver_actor_index) in opp for a in ep.arcs))
    cps = {c.checkpoint_index: c for c in ep.checkpoints}
    add("checkpoint_contiguity", sorted(cps) == list(range(1, len(cps) + 1)))
    add("checkpoint_round_record", all(0 <= c.n_round_end_reports <= len(ep.actors) for c in ep.checkpoints),
        {"closed_by_policy": sum(c.round_closed_by_policy for c in ep.checkpoints),
         "rounds_with_all_reports": sum(c.n_round_end_reports == len(ep.actors) for c in ep.checkpoints),
         "rounds": len(ep.checkpoints)})
    add("cutoff_no_future_rows", all(
        all(ep.sources[i].first_logical_order <= sn.cutoff_logical_order for bag in sn.actor_history_source_indices for i in bag)
        and all(ep.deliveries[i].logical_order <= sn.cutoff_logical_order for bag in sn.arc_history_delivery_indices for i in bag)
        for sn in ep.snapshots) and all(cps[d.checkpoint_index].start_logical_order <= d.logical_order
                                        <= cps[d.checkpoint_index].cutoff_logical_order for d in ep.deliveries))
    add("actor_mask_alignment", all(len(sn.actor_present_mask) == len(ep.actors) == len(sn.actor_scorable_mask)
                                    == len(sn.actor_current_source_indices) == len(sn.actor_history_source_indices)
                                    == len(sn.opened_session_partner_sequence) for sn in ep.snapshots)
        and all(sn.actor_scorable_mask[a.actor_index] == (len(sn.actor_history_source_indices[a.actor_index]) > 0)
                for sn in ep.snapshots for a in ep.actors))
    add("history_is_cumulative", all(
        set(prev.actor_history_source_indices[k]) <= set(nxt.actor_history_source_indices[k])
        for prev, nxt in zip(ep.snapshots, ep.snapshots[1:]) for k in range(len(ep.actors))))
    add("arc_bags_recipient_specific", all(
        all(ep.deliveries[i].sender_actor_index == a.sender_actor_index and
            ep.deliveries[i].receiver_actor_index == a.receiver_actor_index for i in a.delivery_indices)
        and len(set(a.source_indices)) == len(a.source_indices) for a in ep.arcs)
        and len(ep.arcs) == len(ep.opportunity_edges))
    add("reply_linkage_protocol_only", all(
        (t.reply_to_delivery_index == NO_REPLY) or
        (ep.deliveries[t.reply_to_delivery_index].session_index == t.session_index and
         ep.deliveries[t.reply_to_delivery_index].logical_order < t.logical_order and
         ep.deliveries[t.reply_to_delivery_index].sender_actor_index != t.author_actor_index) for t in ep.turns)
        and all(t.reply_to_delivery_index == NO_REPLY for t in ep.turns if t.session_turn_index == 0))
    add("fanout_identity", all(s.n_deliveries == len(s.delivery_indices) >= 1 for s in ep.sources),
        {"fanout_max": ep.lineage["counts"]["fanout_max"]})
    add("text_digest_binding", all(s.text_sha256 == _sha_text(s.text) and s.chars == len(s.text) for s in ep.sources))
    add("legal_access_no_sidecar_no_private_rows", ep.lineage.get("purpose") in CANONICAL_PURPOSES
        and (ep.lineage.get("engineering_only") is True) == (ep.lineage.get("purpose") == "ENGINEERING")
        and "sidecar_present_not_opened" in ep.lineage)
    add("observation_gaps_typed", all(g.kind and g.message_id for g in ep.observation_gaps),
        {"n": len(ep.observation_gaps), "kinds": dict(Counter(g.kind for g in ep.observation_gaps))})
    return out


# ----------------------------------------------------------------------------- write
def episode_to_tables(ep: CanonicalEpisode) -> Dict[str, Any]:
    d = dataclasses.asdict
    return {
        "episode_lineage.json": ep.lineage,
        "actor_roster.json": {"schema": SCHEMA_EPISODE, "actors": [d(a) for a in ep.actors]},
        "checkpoint_boundaries.json": {"schema": SCHEMA_EPISODE, "checkpoints": [d(c) for c in ep.checkpoints]},
        "source_utterances.json": {"schema": SCHEMA_EPISODE, "sources": [d(s) for s in ep.sources]},
        "delivery_events.json": {"schema": SCHEMA_EPISODE, "deliveries": [d(x) for x in ep.deliveries]},
        "communication_sessions.json": {"schema": SCHEMA_EPISODE, "sessions": [d(s) for s in ep.sessions]},
        "session_turns.json": {"schema": SCHEMA_EPISODE, "turns": [d(t) for t in ep.turns]},
        "directed_arc_source_index.json": {"schema": SCHEMA_EPISODE, "arcs": [d(a) for a in ep.arcs]},
        "graphs.json": {"schema": SCHEMA_EPISODE,
                        "opportunity_edge_index_src_dst": [[u for u, _ in ep.opportunity_edges],
                                                           [v for _, v in ep.opportunity_edges]],
                        "realized_edge_index_src_dst": [[u for u, _ in ep.realized_edges],
                                                        [v for _, v in ep.realized_edges]]},
        "checkpoint_snapshot_index.json": {"schema": SCHEMA_EPISODE, "snapshots": [d(s) for s in ep.snapshots]},
        "observation_gaps.json": {"schema": SCHEMA_EPISODE, "gaps": [d(g) for g in ep.observation_gaps]},
    }


COMMIT_RECEIPT = "COMMIT_RECEIPT.json"


def write_canonical_episode(ep: CanonicalEpisode, out_dir: os.PathLike | str, *, require_checks_pass: bool = False) -> Dict[str, Any]:
    """Write the tables into a temp directory, verify, write the commit receipt, then atomically rename to ``out_dir``
    (must not exist). A failed verification leaves nothing at ``out_dir``. Returns the manifest (= receipt)."""
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing canonical output {out}")
    tmp_dir = out.parent / f".{out.name}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=False)
    manifest: Dict[str, Any] = {"schema": "mhguard-canonical-commit-receipt-v1", "unit_id": ep.lineage["unit_id"], "purpose": ep.lineage.get("purpose"),
                                "canonical_builder_version": BUILDER_VERSION, "files": {}}
    try:
        for name, payload in episode_to_tables(ep).items():
            with open(tmp_dir / name, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, sort_keys=True, indent=1)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            manifest["files"][name] = _sha256_file(tmp_dir / name)
        manifest["counts"] = dict(ep.lineage["counts"])
        manifest["checks"] = run_checks(ep)
        failed = [c["id"] for c in manifest["checks"] if not c.get("ok", c.get("passed", True))]
        if require_checks_pass and failed:
            raise IntegrityError(f"{ep.lineage['unit_id']}: canonical checks failed: {failed}")
        manifest["canonical_digest"] = canonical_digest(tmp_dir)
        manifest["committed_at"] = time.time()
        with open(tmp_dir / COMMIT_RECEIPT, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, sort_keys=True, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_dir, out)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return manifest


def read_canonical_tables(out_dir: os.PathLike | str) -> Dict[str, Any]:
    out = Path(out_dir)
    return {name: json.load(open(out / name, encoding="utf-8")) for name in OUTPUT_FILES}
