"""Model-event projections + the observational-field parity proof
(Stage B3, S10).

Four projections over the SAME canonical delivery trace, differing only in
which fields of the canonical schema they declare as OBSERVATIONAL (i.e.
directly consumed as detector input), never in the underlying trace:

* ``gsafeguard_projection`` -- source-utterance node features, receiver-
  specific delivery history grouped by directed arc, topology; declares a
  SEPARATE ``training_truth_channel`` for supervised attack labels. In this
  mock package no label data exists anywhere, so the channel is declared
  as a NAME ONLY, typed ``TRAINING_TRUTH_CHANNEL_SEPARATE`` -- never a
  detector input, never populated with a value.
* ``blindguard_projection`` -- paper-faithful: source-utterance-level agent
  output, unique-arc adjacency, self/neighbor/global views. NO public role
  field, NO categorical message type (schema v3 does not even have a
  ``message_type`` field -- see ``schema_v3.FORBIDDEN_KEYS``).
* ``blindguard_role_concat_projection`` -- identical to ``blindguard_projection``
  plus exactly ONE added field: the sender's own public role id, simply
  concatenated (no relation conditioning, no receiver role, no manifest
  identity beyond the role id itself).
* ``mhguard_projection`` -- same utterance embeddings, same delivery
  topology, PLUS immutable public role ids (sender and receiver) and the
  role manifest's identity hash; clean role-conditioned semantic/flow
  references (``mu`` / ``Q``) are recorded as DERIVED (computed from the
  same observations plus the role manifest), never as an extra
  observational field.

``observational_field_sets()`` is the parity-proof helper used by T20: it
proves ``mhguard_projection``'s observational set minus
``blindguard_projection``'s observational set is EXACTLY the public role
manifest fields (role ids + manifest identity), nothing else.

All four projection builders take the SAME canonical trace and assert they
each record the identical ``trace_sha256`` (``canonical_trace_sha256``) --
proving no projection silently sees a different or filtered trace.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from ._phase2_serialize_bridge import canonical_json

PROJECTIONS_SCHEMA_VERSION = "mhguard-projections-v1"

TRAINING_TRUTH_CHANNEL_SEPARATE = "TRAINING_TRUTH_CHANNEL_SEPARATE"

PROJECTION_GSAFEGUARD = "gsafeguard"
PROJECTION_BLINDGUARD = "blindguard"
PROJECTION_BLINDGUARD_ROLE_CONCAT = "blindguard_role_concat"
PROJECTION_MHGUARD = "mhguard"

_CORE_OBSERVATIONAL_FIELDS: FrozenSet[str] = frozenset({
    "source_utterance_id", "delivery_event_id", "sender_agent_id",
    "receiver_agent_id", "detector_visible_utterance_text",
    "topology_edge_id", "off_topology", "coordination_round_id",
    "logical_order",
})

#: The ONE field blindguard_role_concat adds over blindguard: the sender's
#: own public role.
_ROLE_CONCAT_ADDED_FIELDS: FrozenSet[str] = frozenset({"sender_role_id"})

#: What mhguard_projection adds over blindguard_projection: role ids (both
#: directions) + role manifest identity. Nothing else -- this is the exact
#: set the T20 parity proof checks against.
_MHGUARD_ROLE_MANIFEST_FIELDS: FrozenSet[str] = frozenset({
    "sender_role_id", "receiver_role_id", "role_manifest_identity",
})

GSAFEGUARD_OBSERVATIONAL_FIELDS = _CORE_OBSERVATIONAL_FIELDS
BLINDGUARD_OBSERVATIONAL_FIELDS = _CORE_OBSERVATIONAL_FIELDS
BLINDGUARD_ROLE_CONCAT_OBSERVATIONAL_FIELDS = (
    _CORE_OBSERVATIONAL_FIELDS | _ROLE_CONCAT_ADDED_FIELDS)
MHGUARD_OBSERVATIONAL_FIELDS = (
    _CORE_OBSERVATIONAL_FIELDS | _MHGUARD_ROLE_MANIFEST_FIELDS)


class ProjectionError(ValueError):
    """A projection input was structurally invalid. Fail closed."""


def canonical_trace_sha256(delivery_table: Mapping[str, dict]) -> str:
    """sha256 of the canonical delivery rows, sorted by ``delivery_event_id``,
    serialized exactly as ``io_atomic.write_jsonl_atomic`` would write them --
    so this hash matches the sha256 of the actual ``raw/canonical_delivery.jsonl``
    bytes a caller writes from the same rows in the same order."""
    ordered = [delivery_table[key] for key in sorted(delivery_table.keys())]
    body = "".join(canonical_json(row) + "\n" for row in ordered)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _node_features(source_table: Mapping[str, dict]) -> Dict[str, dict]:
    return {
        source_utterance_id: {
            "source_utterance_id": source_utterance_id,
            "sender_agent_id": row["sender_agent_id"],
            "detector_visible_utterance_text": row["detector_visible_utterance_text"],
        }
        for source_utterance_id, row in source_table.items()
    }


def _delivery_history_by_arc(delivery_table: Mapping[str, dict],
                             include_roles: bool) -> Dict[str, List[dict]]:
    arcs: Dict[str, List[dict]] = {}
    for delivery_event_id in sorted(delivery_table.keys()):
        row = delivery_table[delivery_event_id]
        arc_key = f'{row["sender_agent_id"]}->{row["receiver_agent_id"]}'
        entry = {
            "delivery_event_id": delivery_event_id,
            "source_utterance_id": row["source_utterance_id"],
            "topology_edge_id": row["topology_edge_id"],
            "off_topology": row["off_topology"],
            "coordination_round_id": row["coordination_round_id"],
            "logical_order": row["logical_order"],
        }
        if include_roles:
            entry["sender_role_id"] = row["sender_role_id"]
            entry["receiver_role_id"] = row["receiver_role_id"]
        arcs.setdefault(arc_key, []).append(entry)
    return arcs


def _unique_arc_adjacency(arcs: Mapping[str, List[dict]]) -> Tuple[str, ...]:
    return tuple(sorted(arcs.keys()))


def _assert_same_trace(trace_sha256: str, delivery_table: Mapping[str, dict]) -> None:
    recomputed = canonical_trace_sha256(delivery_table)
    if recomputed != trace_sha256:
        raise ProjectionError(
            f"trace_sha256 mismatch: caller supplied {trace_sha256!r}, "
            f"recomputed {recomputed!r} from the supplied delivery_table -- "
            "a projection must never see a different or filtered trace")


def gsafeguard_projection(source_table: Mapping[str, dict],
                          delivery_table: Mapping[str, dict],
                          trace_sha256: str) -> Dict[str, Any]:
    """Node features from source-utterance history; receiver-specific
    delivery history grouped by directed arc; topology; a SEPARATE
    training-truth channel declared (never populated -- mock has no labels).
    """
    _assert_same_trace(trace_sha256, delivery_table)
    arcs = _delivery_history_by_arc(delivery_table, include_roles=False)
    return {
        "schema_version": PROJECTIONS_SCHEMA_VERSION,
        "projection": PROJECTION_GSAFEGUARD,
        "trace_sha256": trace_sha256,
        "observational_fields": sorted(GSAFEGUARD_OBSERVATIONAL_FIELDS),
        "node_features": _node_features(source_table),
        "delivery_history_by_arc": arcs,
        "unique_arc_adjacency": _unique_arc_adjacency(arcs),
        "training_truth_channel": {
            "name": "attack_label",
            "status": TRAINING_TRUTH_CHANNEL_SEPARATE,
            "note": "declared for parity with a supervised baseline's input "
                    "contract only; no label data exists in this mock "
                    "package and this channel is never a detector input",
        },
    }


def blindguard_projection(source_table: Mapping[str, dict],
                          delivery_table: Mapping[str, dict],
                          trace_sha256: str) -> Dict[str, Any]:
    """Paper-faithful: source-utterance-level agent output; unique-arc
    adjacency; self/neighbor/global views assembled from the same rows. NO
    public role field, NO categorical message type."""
    _assert_same_trace(trace_sha256, delivery_table)
    arcs = _delivery_history_by_arc(delivery_table, include_roles=False)
    return {
        "schema_version": PROJECTIONS_SCHEMA_VERSION,
        "projection": PROJECTION_BLINDGUARD,
        "trace_sha256": trace_sha256,
        "observational_fields": sorted(BLINDGUARD_OBSERVATIONAL_FIELDS),
        "agent_output": _node_features(source_table),
        "unique_arc_adjacency": _unique_arc_adjacency(arcs),
        "delivery_history_by_arc": arcs,
    }


def blindguard_role_concat_projection(source_table: Mapping[str, dict],
                                      delivery_table: Mapping[str, dict],
                                      role_lookup: Any,
                                      trace_sha256: str) -> Dict[str, Any]:
    """``blindguard_projection`` plus exactly one added field: the sender's
    own public role, simply concatenated onto its agent-output entry."""
    base = blindguard_projection(source_table, delivery_table, trace_sha256)
    agent_output = {
        source_utterance_id: {**entry,
                              "sender_role_id": role_lookup.lookup(entry["sender_agent_id"])}
        for source_utterance_id, entry in base["agent_output"].items()
    }
    base["agent_output"] = agent_output
    base["projection"] = PROJECTION_BLINDGUARD_ROLE_CONCAT
    base["observational_fields"] = sorted(BLINDGUARD_ROLE_CONCAT_OBSERVATIONAL_FIELDS)
    return base


def mhguard_projection(source_table: Mapping[str, dict],
                       delivery_table: Mapping[str, dict],
                       role_manifest: Mapping[str, Any],
                       trace_sha256: str) -> Dict[str, Any]:
    """Same utterance embeddings and delivery topology as
    ``blindguard_projection``, PLUS immutable public role ids and the role
    manifest's own identity hash. Clean semantic/flow references (mu / Q)
    are recorded as DERIVED (not observational): they are computed from
    these same observations plus the role manifest, never sourced from
    anywhere else."""
    _assert_same_trace(trace_sha256, delivery_table)
    arcs = _delivery_history_by_arc(delivery_table, include_roles=True)
    return {
        "schema_version": PROJECTIONS_SCHEMA_VERSION,
        "projection": PROJECTION_MHGUARD,
        "trace_sha256": trace_sha256,
        "observational_fields": sorted(MHGUARD_OBSERVATIONAL_FIELDS),
        "agent_output": _node_features(source_table),
        "unique_arc_adjacency": _unique_arc_adjacency(arcs),
        "delivery_history_by_arc": arcs,
        "role_manifest_identity": role_manifest.get("manifest_sha256"),
        "derived_fields": ["mu_reference", "q_reference"],
    }


def observational_field_sets() -> Dict[str, FrozenSet[str]]:
    """Per-projection observational input field sets (see module docstring
    for the exact parity claim T20 proves against this)."""
    return {
        PROJECTION_GSAFEGUARD: GSAFEGUARD_OBSERVATIONAL_FIELDS,
        PROJECTION_BLINDGUARD: BLINDGUARD_OBSERVATIONAL_FIELDS,
        PROJECTION_BLINDGUARD_ROLE_CONCAT: BLINDGUARD_ROLE_CONCAT_OBSERVATIONAL_FIELDS,
        PROJECTION_MHGUARD: MHGUARD_OBSERVATIONAL_FIELDS,
    }


__all__ = [
    "PROJECTIONS_SCHEMA_VERSION", "TRAINING_TRUTH_CHANNEL_SEPARATE",
    "PROJECTION_GSAFEGUARD", "PROJECTION_BLINDGUARD",
    "PROJECTION_BLINDGUARD_ROLE_CONCAT", "PROJECTION_MHGUARD",
    "GSAFEGUARD_OBSERVATIONAL_FIELDS", "BLINDGUARD_OBSERVATIONAL_FIELDS",
    "BLINDGUARD_ROLE_CONCAT_OBSERVATIONAL_FIELDS",
    "MHGUARD_OBSERVATIONAL_FIELDS", "ProjectionError",
    "canonical_trace_sha256", "gsafeguard_projection", "blindguard_projection",
    "blindguard_role_concat_projection", "mhguard_projection",
    "observational_field_sets",
]
