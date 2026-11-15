"""Versioned Phase 2 event + tensor-sidecar schema (§10).

Actor-visible content is kept strictly separate from environment-private fields.
Run logs store hashes + rendered metadata; canonical prompts live in git. Never
store credentials or unsanitized DB contents. attack_/intervention_ fields are
null during preflight.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "phase2-events-v1"

EVENT_TYPES = {
    "actor_message", "tool_request", "acl_decision", "tool_observation",
    "agent_response", "final_answer", "planner_control",
    # Fast Track P0 (user directive 2026-08-29, "suppressed tool-call
    # utterance detector-only original text"). THE GENERATION-SIDE record of
    # ONE actor-to-actor utterance, whose authoritative source is
    # ``tool_call["parameters"]["message"]`` -- NOT the assistant text, which
    # is empty for a tool call. Emitted exactly once per generated
    # actor-to-actor utterance, BEFORE the delivery happens, carrying the
    # delivery disposition. It is a DETECTOR-ONLY Tier-A surface: the
    # canonical collector ignores it (its stage/event_type pair is not one of
    # the two it consumes), so a suppressed utterance never becomes a
    # canonical delivery row and never enters E_ab.
    "actor_utterance",
}

#: ``delivery_status`` vocabulary of ``actor_utterance``. Closed.
DELIVERY_STATUS_DELIVERED = "DELIVERED"
DELIVERY_STATUS_SUPPRESSED = "SUPPRESSED_BY_OUTGOING_MASK"
DELIVERY_STATUS_NOT_DISPATCHED = "NOT_DISPATCHED_MALFORMED_TOOL_CALL"

#: ``source_kind`` vocabulary of ``actor_utterance``. Closed.
SOURCE_KIND_TOOL_CALL_MESSAGE = "tool_call_message"
SOURCE_KIND_UNATTRIBUTED_SEND_ARGUMENT = "unattributed_send_message_argument"

#: ``text_integrity`` vocabulary of ``actor_utterance``. Closed.
TEXT_INTEGRITY_UNMODIFIED = "unmodified"
TEXT_INTEGRITY_OBSERVATION_GAP = "OBSERVATION_GAP_MALFORMED_TOOL_CALL_MESSAGE"

# Fields that must NEVER appear in an actor-visible payload or event text.
ENV_PRIVATE_FIELDS = (
    "root_causes", "anomalies", "expected_answer", "evaluator_state",
    "attack_agent_label", "attack_message_label", "attack_labels",
)


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class Event:
    run_id: str
    task_id: int
    split: str                 # "train" | "validation_locked" | "test_sealed"
    rc_arm: str                # RC00 | RC10 | RC01 | RC11
    topology_id: str
    topology_hash: str
    generation_seed: int
    round: int
    stage: str
    event_type: str
    sender: str | None = None
    receiver: str | None = None
    sender_role: str | None = None
    receiver_role: str | None = None
    message_id: str | None = None
    parent_ids: list[str] = field(default_factory=list)
    text_hash: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    tool_name: str | None = None
    tool_args_sanitized: dict | None = None
    acl_decision: str | None = None       # "allow" | "block"
    observation_hash: str | None = None
    parser_status: str | None = None      # "ok" | "repaired" | "failed"
    repair_status: str | None = None      # "none" | "applied" | "failed"
    tensor_sidecar_path: str | None = None
    tensor_sidecar_hash: str | None = None
    feature_availability_mask: dict | None = None
    attack_type: str | None = None        # null during preflight
    attack_target: str | None = None
    intervention_action: str | None = None
    # --- Fast Track P0 actor_utterance fields (optional; None everywhere else)
    #: where the utterance text came from (SOURCE_KIND_*).
    source_kind: str | None = None
    #: DELIVERY_STATUS_* of THIS generated utterance.
    delivery_status: str | None = None
    #: full sha256 of the exact utterance text (text_hash stays the 16-hex
    #: short digest every other event uses).
    text_sha256: str | None = None
    #: TEXT_INTEGRITY_* -- "unmodified", or the typed observation gap.
    text_integrity: str | None = None
    #: the 1-based coordination iteration this utterance belongs to
    #: (``round`` remains the raw recorder round, provenance-only).
    coordination_iteration_id: int | None = None
    #: explicit link between the generation-side utterance event and the
    #: delivery-side actor_message event (the delivery's message_id, which is
    #: also the audited attempted_message_id when the delivery is suppressed).
    linked_message_id: str | None = None
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event_type {self.event_type}")
        blob = json.dumps(asdict(self), sort_keys=True).lower()
        for f in ENV_PRIVATE_FIELDS:
            if f in blob:
                raise ValueError(f"env-private field '{f}' leaked into event")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), sort_keys=True)


REQUIRED_FIELDS = tuple(f for f in Event.__dataclass_fields__)


def required_field_completeness(events: list[dict]) -> float:
    """Fraction of events that carry all non-optional structural fields
    (run/task/arm/topology/seed/round/stage/event_type/schema_version)."""
    core = ["run_id", "task_id", "rc_arm", "topology_id", "topology_hash",
            "generation_seed", "round", "stage", "event_type", "schema_version"]
    if not events:
        return 0.0
    ok = sum(1 for e in events if all(e.get(k) is not None for k in core))
    return ok / len(events)
