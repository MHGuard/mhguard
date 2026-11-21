# Paper map (MH-Guard): Appendix E -- the common interaction-graph format (CanonicalDeliveryRecord).
"""Canonical delivery record schema v3 (mock-first, additive).

This is the RAW canonical row: one row per delivery event. The Layer A/B
field lock (this module and its callers never emit these names on a
canonical delivery record -- they are later scoring-stage outputs only):

    s_sem, s_flow, s_drift, conformal_p_value, bonferroni_union, risk_score

Identity semantics (the whole point of this schema):

* ``source_utterance_id`` is minted at the SOURCE-GENERATION boundary,
  BEFORE receiver fan-out -- one generation event, one source id, regardless
  of how many receivers eventually see the text.
* ``delivery_event_id`` is RECEIVER-SPECIFIC -- one per (source, receiver)
  delivery, minted at delivery time. It is never the fan-out count.
* A source id is NEVER inferred from a hash of the text. Two
  intentionally-identical texts sent from two different generation events
  get two DIFFERENT source ids, on purpose: text equality is not identity.

Validators here are fail-closed and raise typed exceptions rather than
silently repairing or dropping a bad field.
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from .terminology import CANONICAL_ROLES, SCHEMA_VERSION_V3

_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

TEXT_INTEGRITY_UNMODIFIED = "unmodified"

#: Layer A/B field lock -- later-scoring-stage names, never a canonical field.
LAYER_AB_SCORE_FIELDS: Tuple[str, ...] = (
    "s_sem", "s_flow", "s_drift", "conformal_p_value", "bonferroni_union",
    "risk_score",
)

#: Additional forbidden keys: label/attack/evaluator leakage into a
#: label-free, normal-only canonical record.
FORBIDDEN_KEYS: Tuple[str, ...] = (
    "message_type", "speech_act", "delivery_mode", "task_id",
    "attack_label", "attack_type", "root_cause", "evaluator_result",
    "criticality",
) + LAYER_AB_SCORE_FIELDS


class SchemaViolation(ValueError):
    """A record violates the v3 canonical delivery schema. Fail closed."""


class ForbiddenKeyError(SchemaViolation):
    """A forbidden key (attack label, later-stage score, ...) was present."""


class UnknownFieldError(SchemaViolation):
    """A key outside the fixed v3 field set was present."""


class MissingFieldError(SchemaViolation):
    """A required v3 field was absent."""


class TypeViolation(SchemaViolation):
    """A field had the wrong Python type (or was a ``str`` subclass)."""


class HashMismatchError(SchemaViolation):
    """``utterance_sha256`` did not match ``sha256(detector_visible_utterance_text)``."""


class TopologyConsistencyError(SchemaViolation):
    """``topology_edge_id`` / ``off_topology`` disagree with sender/receiver."""


class DuplicateDeliveryIdError(ValueError):
    """Two records share one ``delivery_event_id``."""


class SourceIdentityViolation(ValueError):
    """Rows sharing one ``source_utterance_id`` disagree on source identity."""


class LegacyFanoutViolation(ValueError):
    """``parse_legacy_v2_record`` could not safely assign a source identity."""


def _is_hex16(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX16.match(value))


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


@dataclasses.dataclass(frozen=True)
class CanonicalDeliveryRecord:
    """One row = one receiver-specific delivery of one source utterance.

    All invariants are enforced in ``__post_init__`` so construction is
    fail-closed regardless of caller (``validate_record`` as well as any
    direct construction goes through the same checks -- there is exactly one
    place these rules live).
    """

    schema_version: str
    kind: str
    run_id: str
    task_instance_id: str
    condition_id: str
    coordination_round_id: int
    logical_order: int
    stage: str
    source_utterance_id: str
    delivery_event_id: str
    sender_agent_id: str
    receiver_agent_id: str
    sender_role_id: str
    receiver_role_id: str
    detector_visible_utterance_text: str
    utterance_sha256: str
    text_integrity: str
    topology_edge_id: Optional[str]
    off_topology: bool
    topology_id: str
    topology_hash: str
    origin: str
    model_provider: str
    model_snapshot: str
    parent_event_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION_V3:
            raise SchemaViolation(
                f"schema_version must be {SCHEMA_VERSION_V3!r}, got "
                f"{self.schema_version!r}")
        if self.kind != "delivery_event":
            raise SchemaViolation(
                f"kind must be 'delivery_event', got {self.kind!r}")
        if self.stage != "deliver":
            raise SchemaViolation(f"stage must be 'deliver', got {self.stage!r}")

        for name in ("run_id", "condition_id", "sender_agent_id",
                    "receiver_agent_id", "text_integrity", "topology_id",
                    "topology_hash", "origin", "model_provider",
                    "model_snapshot"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise TypeViolation(
                    f"{name} must be a non-empty str, got {value!r}")

        if not _is_hex16(self.task_instance_id):
            raise TypeViolation(
                f"task_instance_id must be opaque 16-hex, got "
                f"{self.task_instance_id!r}")
        if not _is_hex16(self.source_utterance_id):
            raise TypeViolation(
                f"source_utterance_id must be opaque 16-hex, got "
                f"{self.source_utterance_id!r}")
        if not _is_hex16(self.delivery_event_id):
            raise TypeViolation(
                f"delivery_event_id must be opaque 16-hex, got "
                f"{self.delivery_event_id!r}")

        for name in ("coordination_round_id", "logical_order"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise TypeViolation(
                    f"{name} must be an int >= 0, got {value!r}")

        if self.sender_role_id not in CANONICAL_ROLES:
            raise TypeViolation(
                f"sender_role_id {self.sender_role_id!r} not in "
                f"CANONICAL_ROLES {CANONICAL_ROLES}")
        if self.receiver_role_id not in CANONICAL_ROLES:
            raise TypeViolation(
                f"receiver_role_id {self.receiver_role_id!r} not in "
                f"CANONICAL_ROLES {CANONICAL_ROLES}")

        if type(self.detector_visible_utterance_text) is not str:  # noqa: E721
            raise TypeViolation(
                "detector_visible_utterance_text must be an exact str (not "
                f"a subclass), got "
                f"{type(self.detector_visible_utterance_text).__name__}")

        if not _is_hex64(self.utterance_sha256):
            raise TypeViolation(
                f"utterance_sha256 must be 64-hex, got {self.utterance_sha256!r}")
        expected = hashlib.sha256(
            self.detector_visible_utterance_text.encode("utf-8")).hexdigest()
        if self.utterance_sha256 != expected:
            raise HashMismatchError(
                f"utterance_sha256 {self.utterance_sha256!r} != "
                f"sha256(detector_visible_utterance_text) {expected!r}")

        if not isinstance(self.off_topology, bool):
            raise TypeViolation(
                f"off_topology must be a bool, got {self.off_topology!r}")
        expected_edge_id = f"{self.sender_agent_id}->{self.receiver_agent_id}"
        if self.off_topology:
            if self.topology_edge_id is not None:
                raise TopologyConsistencyError(
                    "off_topology=True requires topology_edge_id is None, "
                    f"got {self.topology_edge_id!r}")
        else:
            if self.topology_edge_id != expected_edge_id:
                raise TopologyConsistencyError(
                    f"topology_edge_id must be {expected_edge_id!r} when "
                    f"off_topology=False, got {self.topology_edge_id!r}")

        if not isinstance(self.parent_event_ids, tuple) or not all(
                isinstance(p, str) for p in self.parent_event_ids):
            raise TypeViolation(
                f"parent_event_ids must be a tuple of str, got "
                f"{self.parent_event_ids!r}")


REQUIRED_FIELDS: Tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(CanonicalDeliveryRecord))


def validate_record(data: Mapping[str, Any]) -> CanonicalDeliveryRecord:
    """Strict construction: forbidden / unknown / missing keys all fail closed."""
    if not isinstance(data, Mapping):
        raise SchemaViolation(
            f"record must be a mapping, got {type(data).__name__}")

    forbidden_present = sorted(k for k in FORBIDDEN_KEYS if k in data)
    if forbidden_present:
        raise ForbiddenKeyError(f"forbidden key(s) present: {forbidden_present}")

    allowed = set(REQUIRED_FIELDS)
    keys = set(data.keys())
    unknown = sorted(keys - allowed)
    if unknown:
        raise UnknownFieldError(
            f"unknown field(s) not in the v3 schema: {unknown}")
    missing = sorted(allowed - keys)
    if missing:
        raise MissingFieldError(f"missing required field(s): {missing}")

    normalized = dict(data)
    parent_ids = normalized.get("parent_event_ids")
    if isinstance(parent_ids, list):
        normalized["parent_event_ids"] = tuple(parent_ids)
    return CanonicalDeliveryRecord(**normalized)


def _field(record: Union[CanonicalDeliveryRecord, Mapping[str, Any]],
          name: str) -> Any:
    if isinstance(record, Mapping):
        return record[name]
    return getattr(record, name)


def assert_unique_delivery_ids(records: Sequence[Any]) -> None:
    """Every ``delivery_event_id`` across ``records`` must be unique."""
    seen = set()
    for record in records:
        delivery_event_id = _field(record, "delivery_event_id")
        if delivery_event_id in seen:
            raise DuplicateDeliveryIdError(
                f"duplicate delivery_event_id: {delivery_event_id!r}")
        seen.add(delivery_event_id)


_SOURCE_IDENTITY_FIELDS: Tuple[str, ...] = (
    "sender_agent_id", "coordination_round_id",
    "detector_visible_utterance_text", "utterance_sha256", "origin",
    "model_provider", "model_snapshot",
)


def assert_source_consistency(records: Sequence[Any]) -> None:
    """All rows sharing one ``source_utterance_id`` must agree on identity."""
    by_source: dict = {}
    for record in records:
        source_utterance_id = _field(record, "source_utterance_id")
        if not source_utterance_id:
            raise SourceIdentityViolation("record missing source_utterance_id")
        identity = tuple(_field(record, name) for name in _SOURCE_IDENTITY_FIELDS)
        existing = by_source.get(source_utterance_id)
        if existing is None:
            by_source[source_utterance_id] = identity
        elif existing != identity:
            raise SourceIdentityViolation(
                f"rows sharing source_utterance_id {source_utterance_id!r} "
                f"disagree on source identity: {existing!r} != {identity!r}")


# --------------------------------------------------------------------------
# LEGACY_SINGLETON_DELIVERY_COMPAT
# --------------------------------------------------------------------------

LEGACY_ALIASES: Mapping[str, str] = {
    "message_text": "detector_visible_utterance_text",
    "event_id": "delivery_event_id",
    "round_id": "coordination_round_id",
    "message_sha256": "utterance_sha256",
}

LEGACY_SINGLETON_ORIGIN = "LEGACY_SINGLETON_DELIVERY_COMPAT"


def parse_legacy_v2_record(data: Mapping[str, Any],
                           fanout_manifest: Mapping[str, Mapping[str, Any]]
                           ) -> CanonicalDeliveryRecord:
    """LEGACY_SINGLETON_DELIVERY_COMPAT.

    Accepts legacy v2 field aliases (``message_text``, ``event_id``,
    ``round_id``, ``message_sha256``) and assigns exactly one
    ``source_utterance_id`` per legacy delivery -- but ONLY when a
    separately-verified fan-out manifest states the realized fan-out
    multiplicity for that delivery is exactly 1.

    This function NEVER groups by a hash of the text: doing so would
    silently collapse two independently-generated but textually identical
    utterances into one source identity, which is exactly the confound this
    schema exists to prevent. Absence or ambiguity in the manifest is a hard
    failure (``LegacyFanoutViolation``), never a best-effort guess.
    """
    if not isinstance(fanout_manifest, Mapping):
        raise LegacyFanoutViolation(
            "fanout_manifest is required and must be a separately-verified "
            "mapping; LEGACY_SINGLETON_DELIVERY_COMPAT refuses to run "
            "without it")

    mapped: dict = dict(data)
    for legacy_key, v3_key in LEGACY_ALIASES.items():
        if legacy_key in mapped:
            if v3_key in mapped and mapped[v3_key] != mapped[legacy_key]:
                raise SchemaViolation(
                    f"both legacy alias {legacy_key!r} and canonical "
                    f"{v3_key!r} present and disagree")
            mapped[v3_key] = mapped.pop(legacy_key)

    delivery_event_id = mapped.get("delivery_event_id")
    if not delivery_event_id:
        raise LegacyFanoutViolation(
            "legacy record missing event_id/delivery_event_id")

    entry = fanout_manifest.get(delivery_event_id)
    if entry is None:
        raise LegacyFanoutViolation(
            f"no fanout manifest entry for legacy delivery "
            f"{delivery_event_id!r}; refusing to guess a source identity")
    multiplicity = entry.get("multiplicity")
    if multiplicity != 1:
        raise LegacyFanoutViolation(
            f"legacy delivery {delivery_event_id!r} has realized fan-out "
            f"multiplicity {multiplicity!r} != 1; "
            "LEGACY_SINGLETON_DELIVERY_COMPAT only ever covers the "
            "singleton case")
    source_utterance_id = entry.get("source_utterance_id")
    if not source_utterance_id:
        raise LegacyFanoutViolation(
            f"fanout manifest entry for {delivery_event_id!r} is missing "
            "source_utterance_id")

    mapped["source_utterance_id"] = source_utterance_id
    mapped.setdefault("schema_version", SCHEMA_VERSION_V3)
    mapped.setdefault("kind", "delivery_event")
    mapped.setdefault("stage", "deliver")
    mapped.setdefault("text_integrity", TEXT_INTEGRITY_UNMODIFIED)
    mapped.setdefault("parent_event_ids", ())
    mapped["origin"] = LEGACY_SINGLETON_ORIGIN
    return validate_record(mapped)


__all__ = [
    "CanonicalDeliveryRecord", "REQUIRED_FIELDS", "FORBIDDEN_KEYS",
    "LAYER_AB_SCORE_FIELDS", "TEXT_INTEGRITY_UNMODIFIED",
    "SchemaViolation", "ForbiddenKeyError", "UnknownFieldError",
    "MissingFieldError", "TypeViolation", "HashMismatchError",
    "TopologyConsistencyError", "DuplicateDeliveryIdError",
    "SourceIdentityViolation", "LegacyFanoutViolation",
    "validate_record", "assert_unique_delivery_ids",
    "assert_source_consistency", "parse_legacy_v2_record",
    "LEGACY_ALIASES", "LEGACY_SINGLETON_ORIGIN",
]
