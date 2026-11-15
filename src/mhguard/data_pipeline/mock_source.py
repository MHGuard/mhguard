"""Deterministic mock trace generator -- mock-first B1 data layer.

No model, no network: every text field is produced by a pure string
template keyed on ``(seed, source counter)``. Deterministic id minting
reuses ``phase2.defense.serialize.derive_event_id``, whose construction
(``sha256(f"{run_id}:{channel}:{sequence}")[:16]``) is EXACTLY the
"mint via sha256 of run_id/channel/counter" scheme this module needs, so it
is reused rather than re-implemented.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

from ._phase2_serialize_bridge import canonical_json, derive_event_id, text_sha256
from .role_manifest import RoleLookup
from .schema_v3 import CanonicalDeliveryRecord, TEXT_INTEGRITY_UNMODIFIED, validate_record
from .terminology import SCHEMA_VERSION_V3

MODEL_PROVIDER_MOCK = "mock"
MODEL_SNAPSHOT_MOCK = "mock-deterministic-pipeline-v3"
ORIGIN_MOCK_SYNTHETIC = "mock_synthetic_delivery"

#: Distinct derive_event_id channels so source ids and delivery ids can never
#: collide with each other even at the same counter value.
SOURCE_CHANNEL = "mock_source_utterance"
DELIVERY_CHANNEL = "mock_delivery_event"


@dataclass(frozen=True)
class FanoutItem:
    """One generation event: one source utterance fanned out to k receivers.

    ``text`` may be supplied explicitly (e.g. to construct two
    intentionally-identical texts under two distinct source ids); when
    ``None`` a deterministic template is used instead.
    """

    round_id: int
    sender_agent_id: str
    receiver_agent_ids: Tuple[str, ...]
    text: Optional[str] = None


@dataclass(frozen=True)
class MockScenarioSpec:
    run_id: str
    task_instance_id: str
    condition_id: str
    agent_ids: Tuple[str, ...]
    node_roles: Tuple[str, ...]
    topology_edges: Tuple[Tuple[str, str], ...]
    n_rounds: int
    seed: int
    fanout: Tuple[FanoutItem, ...]
    topology_id: str = "mock-topology-v1"

    def __post_init__(self) -> None:
        if len(self.agent_ids) != len(self.node_roles):
            raise ValueError("agent_ids and node_roles must have equal length")
        if self.n_rounds < 1:
            raise ValueError("n_rounds must be >= 1")
        for item in self.fanout:
            if not (0 <= item.round_id < self.n_rounds):
                raise ValueError(
                    f"fanout item round_id {item.round_id} out of range "
                    f"[0, {self.n_rounds})")
            if not item.receiver_agent_ids:
                raise ValueError("fanout item must have at least one receiver")


def _template_text(seed: int, source_counter: int) -> str:
    """Pure deterministic template text. No model call, ever."""
    return f"mock-utterance seed={seed} idx={source_counter}"


def _topology_hash(topology_edges: Sequence[Tuple[str, str]]) -> str:
    edges = sorted(f"{sender}->{receiver}" for sender, receiver in topology_edges)
    return hashlib.sha256(
        canonical_json({"edges": edges}).encode("utf-8")).hexdigest()


def generate_mock_trace(spec: MockScenarioSpec,
                        role_manifest: Mapping) -> List[CanonicalDeliveryRecord]:
    """Deterministic mock delivery trace for one scenario.

    Fan-out: one source utterance delivered to k receivers -> 1 source id,
    k delivery ids, k rows. ``logical_order`` is strictly increasing across
    delivery rows (the unit fan-out is counted by receiver, never rounds).
    """
    lookup = RoleLookup(role_manifest, role_blind=False)
    edge_set = set(spec.topology_edges)
    topology_hash = _topology_hash(spec.topology_edges)

    records: List[CanonicalDeliveryRecord] = []
    source_counter = 0
    delivery_counter = 0
    logical_order = 0

    for item in spec.fanout:
        source_utterance_id = derive_event_id(
            spec.run_id, SOURCE_CHANNEL, source_counter)
        source_counter += 1
        text = (item.text if item.text is not None
               else _template_text(spec.seed, source_counter))
        utterance_sha256 = text_sha256(text)
        sender_role_id = lookup.lookup(item.sender_agent_id)

        for receiver in item.receiver_agent_ids:
            delivery_event_id = derive_event_id(
                spec.run_id, DELIVERY_CHANNEL, delivery_counter)
            delivery_counter += 1
            receiver_role_id = lookup.lookup(receiver)
            on_topology = (item.sender_agent_id, receiver) in edge_set

            row = {
                "schema_version": SCHEMA_VERSION_V3,
                "kind": "delivery_event",
                "run_id": spec.run_id,
                "task_instance_id": spec.task_instance_id,
                "condition_id": spec.condition_id,
                "coordination_round_id": item.round_id,
                "logical_order": logical_order,
                "stage": "deliver",
                "source_utterance_id": source_utterance_id,
                "delivery_event_id": delivery_event_id,
                "sender_agent_id": item.sender_agent_id,
                "receiver_agent_id": receiver,
                "sender_role_id": sender_role_id,
                "receiver_role_id": receiver_role_id,
                "detector_visible_utterance_text": text,
                "utterance_sha256": utterance_sha256,
                "text_integrity": TEXT_INTEGRITY_UNMODIFIED,
                "topology_edge_id": (
                    f"{item.sender_agent_id}->{receiver}" if on_topology else None),
                "off_topology": not on_topology,
                "topology_id": spec.topology_id,
                "topology_hash": topology_hash,
                "origin": ORIGIN_MOCK_SYNTHETIC,
                "model_provider": MODEL_PROVIDER_MOCK,
                "model_snapshot": MODEL_SNAPSHOT_MOCK,
                "parent_event_ids": (),
            }
            records.append(validate_record(row))
            logical_order += 1

    return records


__all__ = [
    "MODEL_PROVIDER_MOCK", "MODEL_SNAPSHOT_MOCK", "ORIGIN_MOCK_SYNTHETIC",
    "SOURCE_CHANNEL", "DELIVERY_CHANNEL", "FanoutItem", "MockScenarioSpec",
    "generate_mock_trace",
]
