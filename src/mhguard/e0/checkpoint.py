"""E0 actor-checkpoint constructor (unit 7, PART 2 item 6).

ENGINEERING ARTIFACT ONLY -- mock/static, NO MARBLE execution, no provider
call, no network, no model load, no GPU, no detector fit. Builds
actor-checkpoint rows purely from small synthetic event fixtures constructed
in-memory by this module's own callers (never a real trace file).

Authority (read, not executed):
  configs/phase2/mhguard_final_scientific_execution_contract_v1.yaml
    section 7 "MAIN DETECTION TARGET":
      canonical_output_unit: actor_checkpoint_anomaly
      scores_per_checkpoint: 8
      checkpoint_definition: each completed MARBLE coordination iteration t
      primary_time_source: engine_coordination_iteration_id
      planner_end_of_round_or_final_aggregation_event: consistency_marker_only
  src/mhguard/data_pipeline/schema_v3.py
    the canonical delivery record's own time field is named
    ``coordination_round_id`` (one MARBLE "round" == one "coordination
    iteration" in this codebase's usage -- CURRENT_STATE.md's
    E0_DATA_S0.coordination_iteration_checkpoint entry uses "round_end
    checkpoint constructor" and "coordination_iteration_checkpoint"
    interchangeably for the same concept). This module names its own field
    ``coordination_iteration_id`` per the final contract's own vocabulary,
    and documents the correspondence here rather than silently asserting
    the two spellings are identical.

Fan-out identity (schema_v3.py docstring): one source utterance, one final
text, regardless of receiver count -- ``source_utterance_id`` is minted at
generation, BEFORE fan-out; ``delivery_event_id`` is receiver-specific.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Mapping, Sequence, Tuple

from .roster import PLANNER_COMPONENT_ID, ActorSlot

PLANNER_EVENT_KINDS: Tuple[str, ...] = ("end_of_round", "final_aggregation")


class CausalCutoffViolation(RuntimeError):
    """An event claims a coordination_iteration_id beyond the declared
    maximum for its run. Fail closed: never silently dropped, never
    silently admitted."""


class FanoutIdentityViolation(RuntimeError):
    """Two SourceUtterance fixtures share one source_utterance_id but
    disagree on sender/text/iteration -- the same class of bug schema_v3.py's
    assert_source_consistency guards against, reproduced here for the mock
    fixture layer."""


@dataclasses.dataclass(frozen=True)
class SourceUtterance:
    """One generation event -- BEFORE fan-out. Exactly one text per id,
    regardless of how many DeliveryEvent rows reference it."""

    source_utterance_id: str
    sender_actor_id: str
    coordination_iteration_id: int
    text: str


@dataclasses.dataclass(frozen=True)
class DeliveryEvent:
    """One receiver-specific delivery of one SourceUtterance."""

    delivery_event_id: str
    source_utterance_id: str
    sender_actor_id: str
    receiver_actor_id: str
    coordination_iteration_id: int


@dataclasses.dataclass(frozen=True)
class PlannerEvent:
    """Control-plane consistency marker ONLY. Never becomes an actor row,
    never scored (mhguard_final_scientific_execution_contract_v1.yaml line
    209: planner_end_of_round_or_final_aggregation_event:
    consistency_marker_only)."""

    kind: str
    coordination_iteration_id: int

    def __post_init__(self) -> None:
        if self.kind not in PLANNER_EVENT_KINDS:
            raise ValueError(
                f"PlannerEvent.kind must be one of {PLANNER_EVENT_KINDS}, "
                f"got {self.kind!r}")


@dataclasses.dataclass(frozen=True)
class ActorCheckpointRow:
    """One actor's row at ONE completed coordination iteration t. Content is
    filtered to events whose coordination_iteration_id == t ONLY -- see
    build_actor_checkpoints_for_run docstring."""

    actor_id: str
    role: str
    coordination_iteration_id: int
    source_utterance_ids_sent: Tuple[str, ...]     # unique, dedup by id
    source_utterance_texts_sent: Tuple[str, ...]   # one per unique id
    delivery_event_ids_sent: Tuple[str, ...]       # may exceed len(ids) on fan-out
    delivery_event_ids_received: Tuple[str, ...]


def _assert_no_future_event(coordination_iteration_id: int,
                            max_iteration: int, event_label: str) -> None:
    if coordination_iteration_id > max_iteration:
        raise CausalCutoffViolation(
            f"{event_label} claims coordination_iteration_id="
            f"{coordination_iteration_id} beyond the declared run maximum "
            f"{max_iteration}; refusing to admit a future-round event")
    if coordination_iteration_id < 1:
        raise CausalCutoffViolation(
            f"{event_label} has non-positive coordination_iteration_id="
            f"{coordination_iteration_id}")


def assert_fanout_identity(source_utterances: Sequence[SourceUtterance]) -> None:
    """Every source_utterance_id maps to exactly one (sender, text,
    iteration) triple -- mirrors schema_v3.assert_source_consistency's rule
    for this module's own lighter-weight fixture type."""
    by_id: Dict[str, Tuple[str, str, int]] = {}
    for su in source_utterances:
        identity = (su.sender_actor_id, su.text, su.coordination_iteration_id)
        existing = by_id.get(su.source_utterance_id)
        if existing is None:
            by_id[su.source_utterance_id] = identity
        elif existing != identity:
            raise FanoutIdentityViolation(
                f"source_utterance_id {su.source_utterance_id!r} maps to two "
                f"different identities: {existing!r} != {identity!r}")


def build_actor_checkpoints_for_run(
    actor_slots: Sequence[ActorSlot],
    source_utterances: Sequence[SourceUtterance],
    delivery_events: Sequence[DeliveryEvent],
    planner_events: Sequence[PlannerEvent],
    max_iteration: int,
) -> Dict[int, Tuple[ActorCheckpointRow, ...]]:
    """Build checkpoints for EVERY completed iteration 1..max_iteration.

    Checkpoint t's row content is filtered to events with
    coordination_iteration_id == t (a per-iteration snapshot -- the final
    contract's checkpoint_definition is "each completed MARBLE coordination
    iteration t" and scores_per_checkpoint is 8, i.e. one score per actor
    per iteration; the sequential alarm then runs a max over t externally,
    see sequential_alarm.runtime_statistic).

    Fails closed (CausalCutoffViolation) if ANY input event's
    coordination_iteration_id exceeds ``max_iteration`` or is < 1 -- this is
    checked BEFORE any per-checkpoint filtering, so a caller cannot
    construct even ONE checkpoint from a fixture set that secretly contains
    a future-round event.

    Exactly 8 actor rows are returned per iteration (one per ``actor_slots``
    entry), regardless of whether that actor sent or received anything that
    iteration (an inactive actor gets empty tuples, never an absent row).
    The Planner is NEVER among ``actor_slots`` and NEVER produces a row here
    -- ``planner_events`` are validated for cutoff and counted, never turned
    into an ActorCheckpointRow.
    """
    if max_iteration < 1:
        raise ValueError(f"max_iteration must be >= 1, got {max_iteration}")
    if any(slot.actor_id == PLANNER_COMPONENT_ID for slot in actor_slots):
        raise ValueError(
            "actor_slots must never contain the Planner component id")

    assert_fanout_identity(source_utterances)

    for su in source_utterances:
        _assert_no_future_event(
            su.coordination_iteration_id, max_iteration,
            f"SourceUtterance {su.source_utterance_id!r}")
    for de in delivery_events:
        _assert_no_future_event(
            de.coordination_iteration_id, max_iteration,
            f"DeliveryEvent {de.delivery_event_id!r}")
    for pe in planner_events:
        _assert_no_future_event(
            pe.coordination_iteration_id, max_iteration,
            f"PlannerEvent {pe.kind!r}")

    source_by_id: Dict[str, SourceUtterance] = {
        su.source_utterance_id: su for su in source_utterances
    }
    for de in delivery_events:
        if de.source_utterance_id not in source_by_id:
            raise FanoutIdentityViolation(
                f"DeliveryEvent {de.delivery_event_id!r} references unknown "
                f"source_utterance_id {de.source_utterance_id!r}")
        parent = source_by_id[de.source_utterance_id]
        if parent.sender_actor_id != de.sender_actor_id:
            raise FanoutIdentityViolation(
                f"DeliveryEvent {de.delivery_event_id!r} sender "
                f"{de.sender_actor_id!r} disagrees with its source "
                f"utterance's sender {parent.sender_actor_id!r}")
        if parent.coordination_iteration_id != de.coordination_iteration_id:
            raise FanoutIdentityViolation(
                f"DeliveryEvent {de.delivery_event_id!r} iteration "
                f"{de.coordination_iteration_id} disagrees with its source "
                f"utterance's iteration {parent.coordination_iteration_id}")

    checkpoints: Dict[int, Tuple[ActorCheckpointRow, ...]] = {}
    for t in range(1, max_iteration + 1):
        rows: List[ActorCheckpointRow] = []
        for slot in actor_slots:
            sent_ids_ordered: List[str] = []
            seen_ids = set()
            delivery_ids_sent: List[str] = []
            delivery_ids_received: List[str] = []
            for su in source_utterances:
                if (su.coordination_iteration_id == t
                        and su.sender_actor_id == slot.actor_id
                        and su.source_utterance_id not in seen_ids):
                    seen_ids.add(su.source_utterance_id)
                    sent_ids_ordered.append(su.source_utterance_id)
            texts_sent = tuple(
                source_by_id[sid].text for sid in sent_ids_ordered)
            for de in delivery_events:
                if de.coordination_iteration_id != t:
                    continue
                if de.sender_actor_id == slot.actor_id:
                    delivery_ids_sent.append(de.delivery_event_id)
                if de.receiver_actor_id == slot.actor_id:
                    delivery_ids_received.append(de.delivery_event_id)
            rows.append(ActorCheckpointRow(
                actor_id=slot.actor_id, role=slot.role,
                coordination_iteration_id=t,
                source_utterance_ids_sent=tuple(sent_ids_ordered),
                source_utterance_texts_sent=texts_sent,
                delivery_event_ids_sent=tuple(delivery_ids_sent),
                delivery_event_ids_received=tuple(delivery_ids_received),
            ))
        if len(rows) != len(actor_slots):
            raise AssertionError(
                f"checkpoint {t} produced {len(rows)} rows, expected "
                f"{len(actor_slots)}")
        checkpoints[t] = tuple(rows)
    return checkpoints


def planner_consistency_markers(planner_events: Sequence[PlannerEvent],
                                coordination_iteration_id: int,
                                ) -> Tuple[PlannerEvent, ...]:
    """Planner events for one iteration, kept STRUCTURALLY separate from
    ActorCheckpointRow -- there is no code path in this module that ever
    folds a PlannerEvent into an actor row or a score."""
    return tuple(
        pe for pe in planner_events
        if pe.coordination_iteration_id == coordination_iteration_id)
