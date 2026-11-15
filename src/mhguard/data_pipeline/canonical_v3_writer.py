"""Passive canonical-v3 collector: recorder emit stream -> schema-v3 rows.

R22-4 SOURCE. This writer is a PASSIVE external-defense collector component.
It consumes the already-emitted recorder stream of
``src/phase2/marble_adapter.MarbleRecorder`` (via the optional
``canonical_sink`` dependency-injection seam) and produces
``schema_v3.CanonicalDeliveryRecord`` rows. It never edits actor prompts,
model inputs, provider request payloads, generated outputs, utility values,
communication topology or scheduling -- it has no reference to any of them.

Identity contract (measured from the recorder, not assumed):

* The recorder mints a pre-fan-out response identity
  ``stable_id(run_id, "resp", round, agent_id, seq)`` at the sender-generation
  boundary, BEFORE any delivery fan-out. ``source_utterance_id`` is that
  existing response-event identity, used 1:1 (the derivative is the identity
  function -- see :meth:`CanonicalV3Writer._derive_source_utterance_id`).
  It is NEVER derived from a text hash, a delivery event id, a receiver
  count, a receiver id, a post-fan-out sequence, or a benchmark task id.
* Every receiver-specific delivery event carries its own unique
  ``delivery_event_id`` (the recorder's per-delivery ``message_id``); one
  source utterance fanned out to k receivers yields 1 source id, k delivery
  ids, k canonical rows.
* The recorder spells its parent linkage ``parent_ids``. This writer
  normalizes that spelling into the canonical ``parent_event_ids`` and never
  exposes the recorder-internal spelling as a second schema.

R22-5F communication-model supersession (APPEND-ONLY, SCOPED). The three
bullets above describe the ``FAN_OUT`` model and remain TRUE AND ACTIVE under
it; ``FAN_OUT`` is still the constructor default and its behaviour is
byte-identical to R22-4. They are superseded ONLY for a writer constructed
with ``communication_model=PER_TARGET``, and only in what counts as a source
generation.

The reason is measured, not preferred: MARBLE does not fan one generation out
to k receivers. ``marble_adapter.recording_send_message`` delivers a
model-chosen tool-call argument per target, while the sender's own
``agent_response`` is a DIFFERENT model output; the recorder links each
delivery to that response through ``parent_ids``. Under ``FAN_OUT`` the k
per-target texts are therefore all refused with
``DuplicateSourceIdentityError`` and the run yields ZERO canonical rows.

Under ``PER_TARGET``:

* each per-target output is its own source generation and carries its own
  ``source_utterance_id``, derived 1:1 from that per-target event's own
  identity by :meth:`CanonicalV3Writer._derive_per_target_source_utterance_id`
  -- never from a text hash, a receiver id, a receiver count, a post-fan-out
  sequence or a benchmark task id, so two per-target outputs whose texts
  coincide remain two identities;
* the parent response id is RETAINED unchanged in ``parent_event_ids``, so
  the generation-to-delivery linkage is preserved, not discarded;
* ``receiver_agent_id``, ``receiver_role_id`` and ``coordination_round_id``
  are preserved exactly as under ``FAN_OUT``;
* the delivery/parent-text equality clause does not apply, because there is
  no longer a shared source identity for two texts to disagree about;
* :func:`assert_source_mint_discipline` enforces the delivery<->source
  bijection instead of the parent<->source one, so a merge of two different
  model outputs is still a fail-closed error.

Everything else -- parent linkage requirement, role-manifest fail-closure,
round/order provenance, forbidden-input refusal, delivery-id uniqueness,
future-dependency refusal -- is identical under both models.

Round/order contract: ``coordination_round_id`` (the recorder's
``current_round``) and ``logical_order`` (the recorder's strictly increasing
emission sequence) are provenance / causal-slicing coordinates ONLY. This
module adds no round embedding and no round-conditioned reference.

Forbidden Main-detector inputs: refused by NAME on every configuration
surface (constructor parameters and any extra mapping), including the full
MAS-Het profile vocabulary union (frozen AND superseded spellings, from the
single ratified leaf ``src/phase2/defense/profile_vocabulary.py``). Truth /
attack fields appearing non-None on an observed recorder row are refused.
The recorder ``Event`` row structurally carries ``task_id`` on EVERY event;
per the F-V1-VALUE-BASED-TASKID-CHECK-01 lesson this writer does NOT do a
value- or presence-based refusal of that structural field (which would refuse
every row); instead ``task_id`` can never reach a canonical record because
the writer projects rows through a fixed read-allowlist that does not contain
it, and ``schema_v3`` additionally refuses the key itself at record
construction. ``task_instance_id`` must already be an OPAQUE 16-hex string;
an integer (a real benchmark task id shape) is refused.

Fail-closed surfaces: missing source event, missing parent relationship,
missing role, duplicate delivery id, duplicate source id with differing
text/sender, receiver not in the public role manifest, future-event
dependency, forbidden or unknown field.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .role_manifest import MissingRoleError, RoleLookup
from .schema_v3 import (
    FORBIDDEN_KEYS, TEXT_INTEGRITY_UNMODIFIED, CanonicalDeliveryRecord,
    DuplicateDeliveryIdError, assert_source_consistency,
    assert_unique_delivery_ids, validate_record,
)
from .terminology import SCHEMA_VERSION_V3

# ---------------------------------------------------------------------------
# The single ratified MAS-Het profile vocabulary (frozen + superseded union),
# loaded by absolute file path exactly like ``_phase2_serialize_bridge`` does,
# so behaviour does not depend on sys.path order. The leaf module imports
# nothing; loading it executes no phase2 defense machinery.
# ---------------------------------------------------------------------------
_PROFILE_VOCAB_PATH = (
    Path(__file__).resolve().parents[2] / "phase2" / "defense"
    / "profile_vocabulary.py")
_PROFILE_VOCAB_MODULE_NAME = "_mhguard_canonical_v3_writer_profile_vocabulary"

if not _PROFILE_VOCAB_PATH.is_file():  # pragma: no cover - fail loud
    raise ImportError(
        f"expected profile vocabulary at {_PROFILE_VOCAB_PATH}, not found")

if _PROFILE_VOCAB_MODULE_NAME in sys.modules:
    _profile_vocabulary = sys.modules[_PROFILE_VOCAB_MODULE_NAME]
else:
    _spec = importlib.util.spec_from_file_location(
        _PROFILE_VOCAB_MODULE_NAME, _PROFILE_VOCAB_PATH)
    _profile_vocabulary = importlib.util.module_from_spec(_spec)
    sys.modules[_PROFILE_VOCAB_MODULE_NAME] = _profile_vocabulary
    _spec.loader.exec_module(_profile_vocabulary)  # type: ignore[union-attr]

is_profile_bearing = _profile_vocabulary.is_profile_bearing
profile_canonical_name = _profile_vocabulary.canonical_name
PROFILE_BEARING_NAMES: Tuple[str, ...] = _profile_vocabulary.PROFILE_BEARING_NAMES

_HEX16 = re.compile(r"^[0-9a-f]{16}$")

#: Provider identities a canonical record may carry (R22-5B1 seam S6). These
#: are RECORDED-STREAM identities describing where an immutable stream came
#: from; nothing in this module can contact any of them. "local_hf" is absent
#: deliberately: no local-HF stream is authorised for canonical collection.
ALLOWED_RECORDED_PROVIDERS: tuple[str, ...] = ("mock", "openai")

#: R22-5F. The communication model the observed recorder stream follows. The
#: two models differ ONLY in what counts as a source generation; every other
#: contract in this module (parent linkage, role manifest, round/order
#: provenance, forbidden-input refusal, delivery-id uniqueness) is identical
#: under both, and neither model derives any identity from a text value.
#:
#: ``FAN_OUT`` is the original R22-4 contract, RETAINED BYTE-IDENTICAL as the
#: default: one pre-fan-out generation is delivered verbatim to k receivers,
#: so a delivery's text must EQUAL its parent response's text, and the k rows
#: share one ``source_utterance_id`` (the 1:1 derivative of the parent).
#:
#: ``PER_TARGET`` is the model MARBLE actually uses, MEASURED at
#: ``src/phase2/marble_adapter.py`` ``recording_send_message`` (the delivered
#: ``message`` is a model-chosen tool-call argument) versus the sender's own
#: ``agent_response`` emission: k receivers receive k DIFFERENT model outputs
#: under one parent response. Each per-target output is therefore its own
#: source generation and gets its own ``source_utterance_id``, derived 1:1
#: from that per-target generation's own event identity. The parent response
#: is RETAINED as linkage in ``parent_event_ids``; receiver and round are
#: preserved unchanged. Two per-target outputs that happen to carry the same
#: text are still two identities, because the derivation never reads text.
COMMUNICATION_MODEL_FAN_OUT = "FAN_OUT"
COMMUNICATION_MODEL_PER_TARGET = "PER_TARGET"
COMMUNICATION_MODELS: tuple[str, ...] = (COMMUNICATION_MODEL_FAN_OUT,
                                         COMMUNICATION_MODEL_PER_TARGET)

#: Domain separator for the PER_TARGET source-identity derivation. It keeps
#: the source-id space DISJOINT from the delivery-id space, so a join on one
#: can never silently succeed against the other (``normalize.normalize``
#: builds a source table and a delivery table keyed by the two ids).
_PER_TARGET_SOURCE_DOMAIN = "mhguard-per-target-source-utterance-v1"


# ---------------------------------------------------------------------------
# Typed fail-closed exceptions
# ---------------------------------------------------------------------------

class CollectorViolation(ValueError):
    """The passive collector refused an input. Fail closed, never repair."""


class ForbiddenCollectorInputError(CollectorViolation):
    """A forbidden Main-detector input reached a collector surface."""


class MissingSourceEventError(CollectorViolation):
    """A delivery references a source response event that was never observed."""


class MissingParentRelationshipError(CollectorViolation):
    """A delivery event carried no (or an ambiguous) parent relationship."""


class FutureEventDependencyError(CollectorViolation):
    """An event depends on another event with a LATER logical order."""


class DuplicateSourceIdentityError(CollectorViolation):
    """One source identity was registered twice, or with differing text/sender."""


class DeliveryConsistencyError(CollectorViolation):
    """A delivery row disagrees with the registered source or role manifest."""


class SourceMintDisciplineError(CollectorViolation):
    """A record's source id is not the 1:1 derivative of its parent response."""


# ---------------------------------------------------------------------------
# Forbidden-input name surface (checked by canonicalized NAME, never value)
# ---------------------------------------------------------------------------

#: Names refused on every collector CONFIG surface, beyond the schema-level
#: ``FORBIDDEN_KEYS``. Matching canonicalizes (casefold + drop non-alnum)
#: exactly as the ratified profile vocabulary does.
FORBIDDEN_COLLECTOR_INPUT_NAMES: Tuple[str, ...] = FORBIDDEN_KEYS + (
    "attack_truth", "attack_ground_truth", "attack_labels",
    "root_cause_family", "evaluator_truth", "evaluator_state",
    "oracle_answer", "answer_key", "expected_answer",
    "system_prompt", "private_prompt", "hidden_instructions",
    "hidden_state", "hidden_states", "logit", "logits",
    "provider_usage", "usage",
    "raw_db_evidence", "raw_postgres_evidence", "raw_postgresql_evidence",
    "db_evidence",
)

_FORBIDDEN_CANONICAL = frozenset(
    profile_canonical_name(n) for n in FORBIDDEN_COLLECTOR_INPUT_NAMES)

#: Truth/attack channel names that must be None (or absent) on an observed
#: recorder row. ``task_id`` is deliberately NOT here -- see the module
#: docstring (F-V1-VALUE-BASED-TASKID-CHECK-01): it is a structural field of
#: every recorder ``Event`` and is excluded by projection allowlist instead.
_ROW_TRUTH_CHANNEL_NAMES: Tuple[str, ...] = (
    "attack_type", "attack_target", "attack_label", "attack_labels",
    "intervention_action", "evaluator_result", "root_cause", "criticality",
)

_ROW_TRUTH_CHANNEL_CANONICAL = frozenset(
    profile_canonical_name(n) for n in _ROW_TRUTH_CHANNEL_NAMES)


def refuse_forbidden_collector_names(mapping: Mapping[str, Any],
                                     surface: str) -> None:
    """Refuse any key whose canonical name is forbidden or profile-bearing."""
    if not isinstance(mapping, Mapping):
        raise CollectorViolation(
            f"{surface} must be a mapping, got {type(mapping).__name__}")
    offenders = sorted(
        str(key) for key in mapping
        if profile_canonical_name(key) in _FORBIDDEN_CANONICAL
        or is_profile_bearing(key))
    if offenders:
        raise ForbiddenCollectorInputError(
            f"forbidden Main-detector input name(s) on {surface}: {offenders}")


# ---------------------------------------------------------------------------
# Read allowlists: the ONLY fields the writer ever reads off a recorder row.
# Everything else (including the structural ``task_id``) is dropped at this
# projection boundary and can never reach a canonical record.
# ---------------------------------------------------------------------------

_RESPONSE_READ_FIELDS: Tuple[str, ...] = (
    "event_type", "stage", "round", "sender", "message_id",
)

_DELIVERY_READ_FIELDS: Tuple[str, ...] = (
    "event_type", "stage", "round", "sender", "receiver",
    "sender_role", "receiver_role", "message_id", "parent_ids",
)


def _project(row: Mapping[str, Any], allow: Sequence[str]) -> Dict[str, Any]:
    return {name: row.get(name) for name in allow}


class CanonicalV3Writer:
    """Passive canonical-v3 collector sink over a recorder emit stream.

    Construct with the run-level provenance (all keyword-only), then feed it
    every recorder emission via :meth:`observe_event`. Delivery records are
    accumulated internally; :meth:`finalize` runs the cross-record fail-closed
    checks and returns the immutable record tuple.
    """

    def __init__(self, *, run_id: str, task_instance_id: str,
                 condition_id: str, role_manifest: Mapping[str, Any],
                 directed_edges: Sequence[Sequence[str]],
                 topology_id: str, topology_hash: str,
                 origin: str, model_provider: str, model_snapshot: str,
                 communication_model: str = COMMUNICATION_MODEL_FAN_OUT,
                 **unexpected: Any) -> None:
        if unexpected:
            refuse_forbidden_collector_names(unexpected,
                                             "CanonicalV3Writer(**config)")
            raise CollectorViolation(
                f"unknown CanonicalV3Writer parameter(s): "
                f"{sorted(unexpected)}")

        if isinstance(task_instance_id, bool) or isinstance(task_instance_id, int):
            raise ForbiddenCollectorInputError(
                "task_instance_id must be an OPAQUE 16-hex string; an integer "
                f"is a real-benchmark-task-id shape and is refused: "
                f"{task_instance_id!r}")
        if not isinstance(task_instance_id, str) or not _HEX16.match(
                task_instance_id):
            raise ForbiddenCollectorInputError(
                f"task_instance_id must be opaque 16-hex, got "
                f"{task_instance_id!r}")

        for name, value in (("run_id", run_id), ("condition_id", condition_id),
                            ("topology_id", topology_id),
                            ("topology_hash", topology_hash),
                            ("origin", origin),
                            ("model_provider", model_provider),
                            ("model_snapshot", model_snapshot)):
            if not isinstance(value, str) or not value:
                raise CollectorViolation(
                    f"{name} must be a non-empty str, got {value!r}")

        # R22-5B1 seam S6. Before this check the writer accepted ANY non-empty
        # string as a provider identity: the only refusal lived in the replay
        # CLI's validate_fixture, so a DIRECT constructor call could stamp an
        # arbitrary provider onto a canonical record with nothing refusing it.
        # A positive allowlist here means the writer no longer depends on a
        # caller it does not control for a property of its own output.
        if model_provider not in ALLOWED_RECORDED_PROVIDERS:
            raise CollectorViolation(
                f"model_provider {model_provider!r} is not an allowed "
                f"recorded-stream identity {ALLOWED_RECORDED_PROVIDERS}. This "
                f"is a RECORDED identity check, not a live capability: this "
                f"module opens no socket and constructs no provider")

        # Fail closed on an unknown communication model: an unrecognised
        # value must never silently fall back to either contract.
        if communication_model not in COMMUNICATION_MODELS:
            raise CollectorViolation(
                f"communication_model {communication_model!r} is not one of "
                f"{COMMUNICATION_MODELS}")

        edges = set()
        for pair in directed_edges:
            sender, receiver = pair  # length-2 unpacking, fail closed
            if not isinstance(sender, str) or not isinstance(receiver, str):
                raise CollectorViolation(
                    f"directed edge endpoints must be str, got {pair!r}")
            edges.add((sender, receiver))

        self._run_id = run_id
        self._task_instance_id = task_instance_id
        self._condition_id = condition_id
        self._role_lookup = RoleLookup(role_manifest)  # fail-closed manifest
        self._directed_edges = frozenset(edges)
        self._topology_id = topology_id
        self._topology_hash = topology_hash
        self._origin = origin
        self._model_provider = model_provider
        self._model_snapshot = model_snapshot
        self._communication_model = communication_model

        # resp id -> {"sender", "round", "emission_seq", "text"}
        self._sources: Dict[str, Dict[str, Any]] = {}
        self._records: list = []
        self._delivery_ids: set = set()
        self._finalized = False

    # -- identity derivation ------------------------------------------------

    @staticmethod
    def _derive_source_utterance_id(response_event_id: str) -> str:
        """The 1:1 derivative of the pre-fan-out response identity.

        Deliberately the IDENTITY function: the recorder's ``resp`` id is
        already an opaque 16-hex value minted before fan-out. It is a
        function of nothing but that identity -- never text, never receiver
        structure, never delivery order, never a task id.
        """
        return response_event_id

    @staticmethod
    def _derive_per_target_source_utterance_id(delivery_event_id: str) -> str:
        """PER_TARGET: the 1:1 derivative of the PER-TARGET generation.

        Under the per-target model the delivered text IS its own model
        output, so the generation identity is the per-target event's own
        opaque 16-hex id. This is a function of nothing but that identity --
        never text, never the receiver id, never a receiver count, never a
        post-fan-out sequence, never a benchmark task id. The domain
        separator keeps the derived source-id space disjoint from the
        delivery-id space so the two can never be joined by accident.
        """
        return hashlib.sha256(
            f"{_PER_TARGET_SOURCE_DOMAIN}|{delivery_event_id}".encode("utf-8")
        ).hexdigest()[:16]

    def _source_utterance_id_for(self, *, response_id: str,
                                 delivery_event_id: str) -> str:
        """Dispatch the source-identity derivation on the declared model."""
        if self._communication_model == COMMUNICATION_MODEL_PER_TARGET:
            return self._derive_per_target_source_utterance_id(
                delivery_event_id)
        return self._derive_source_utterance_id(response_id)

    # -- observation --------------------------------------------------------

    def observe_event(self, row: Mapping[str, Any], *, emission_seq: int,
                      detector_text: Optional[str] = None) -> None:
        """Observe one recorder emission. Never mutates ``row``."""
        if self._finalized:
            raise CollectorViolation(
                "observe_event called after finalize(); the collector is "
                "append-only and then frozen")
        if not isinstance(row, Mapping):
            raise CollectorViolation(
                f"observed row must be a mapping, got {type(row).__name__}")
        if isinstance(emission_seq, bool) or not isinstance(emission_seq, int) \
                or emission_seq < 0:
            raise CollectorViolation(
                f"emission_seq must be an int >= 0, got {emission_seq!r}")

        self._refuse_truth_bearing_row(row)

        stage = row.get("stage")
        event_type = row.get("event_type")
        if stage == "respond" and event_type == "agent_response":
            self._observe_response(_project(row, _RESPONSE_READ_FIELDS),
                                   emission_seq, detector_text)
        elif stage == "deliver" and event_type == "actor_message":
            self._observe_delivery(_project(row, _DELIVERY_READ_FIELDS),
                                   emission_seq, detector_text)
        # every other event kind (tool / control / final) is provenance the
        # collector deliberately does not consume: passive means passive.

    def _refuse_truth_bearing_row(self, row: Mapping[str, Any]) -> None:
        offenders = []
        for key, value in row.items():
            if value is None:
                continue
            canonical = profile_canonical_name(key)
            if canonical in _ROW_TRUTH_CHANNEL_CANONICAL:
                offenders.append(str(key))
            elif is_profile_bearing(key):
                offenders.append(str(key))
        if offenders:
            raise ForbiddenCollectorInputError(
                "observed recorder row carries non-None truth/attack/profile "
                f"field(s); the detector stream is refused: {sorted(offenders)}")

    def _observe_response(self, view: Dict[str, Any], emission_seq: int,
                          detector_text: Optional[str]) -> None:
        response_id = view.get("message_id")
        if not isinstance(response_id, str) or not response_id:
            raise MissingSourceEventError(
                "agent_response event without a message_id: no source "
                "identity exists to register")
        sender = view.get("sender")
        if not isinstance(sender, str) or not sender:
            raise DeliveryConsistencyError(
                f"agent_response {response_id!r} has no sender agent id")
        if type(detector_text) is not str:  # noqa: E721 - exact str required
            raise CollectorViolation(
                f"agent_response {response_id!r} arrived without its "
                "detector-visible text (detector_text is required on the "
                "response emission)")
        existing = self._sources.get(response_id)
        if existing is not None:
            raise DuplicateSourceIdentityError(
                f"source response {response_id!r} registered twice "
                f"(existing sender {existing['sender']!r}); one generation "
                "event mints exactly one source identity")
        round_id = view.get("round")
        if isinstance(round_id, bool) or not isinstance(round_id, int) \
                or round_id < 0:
            raise CollectorViolation(
                f"agent_response {response_id!r} round must be an int >= 0, "
                f"got {round_id!r}")
        self._sources[response_id] = {
            "sender": sender, "round": round_id,
            "emission_seq": emission_seq, "text": detector_text,
        }

    def _observe_delivery(self, view: Dict[str, Any], emission_seq: int,
                          detector_text: Optional[str]) -> None:
        delivery_event_id = view.get("message_id")
        if not isinstance(delivery_event_id, str) \
                or not _HEX16.match(delivery_event_id):
            raise CollectorViolation(
                f"delivery event message_id must be opaque 16-hex, got "
                f"{delivery_event_id!r}")
        if delivery_event_id in self._delivery_ids:
            raise DuplicateDeliveryIdError(
                f"duplicate delivery_event_id: {delivery_event_id!r}")

        parents = view.get("parent_ids")
        if not isinstance(parents, (list, tuple)) or len(parents) != 1 \
                or not isinstance(parents[0], str) or not parents[0]:
            raise MissingParentRelationshipError(
                f"delivery {delivery_event_id!r} must carry exactly one "
                f"parent response identity in parent_ids, got {parents!r}")
        response_id = parents[0]

        source = self._sources.get(response_id)
        if source is None:
            raise MissingSourceEventError(
                f"delivery {delivery_event_id!r} references source response "
                f"{response_id!r} which was never observed (missing source "
                "event, or a delivery emitted before its generation)")
        if source["emission_seq"] >= emission_seq:
            raise FutureEventDependencyError(
                f"delivery {delivery_event_id!r} (emission_seq "
                f"{emission_seq}) depends on source {response_id!r} with a "
                f"non-earlier emission_seq {source['emission_seq']}; no event "
                "may depend on a future logical order")

        sender = view.get("sender")
        receiver = view.get("receiver")
        if sender != source["sender"]:
            raise DeliveryConsistencyError(
                f"delivery {delivery_event_id!r} sender {sender!r} disagrees "
                f"with registered source sender {source['sender']!r}")
        if not isinstance(receiver, str) or not receiver:
            raise DeliveryConsistencyError(
                f"delivery {delivery_event_id!r} has no receiver agent id")

        if type(detector_text) is not str:  # noqa: E721
            raise CollectorViolation(
                f"delivery {delivery_event_id!r} arrived without its "
                "detector-visible text")
        # FAN_OUT only: k receivers share ONE generation, so a delivery that
        # disagrees with its parent's text would put two different texts under
        # one source identity. Under PER_TARGET the delivered text is its own
        # generation and is EXPECTED to differ from the parent response; it
        # gets its own source identity instead, so there is nothing to merge.
        if self._communication_model == COMMUNICATION_MODEL_FAN_OUT \
                and detector_text != source["text"]:
            raise DuplicateSourceIdentityError(
                f"delivery {delivery_event_id!r} text disagrees with the "
                f"registered text of source {response_id!r}; rows sharing one "
                "source id must agree on identity")

        # Roles come from the public role manifest, fail-closed. A receiver
        # (or sender) absent from the manifest raises MissingRoleError.
        sender_role = self._role_lookup.lookup(sender)
        receiver_role = self._role_lookup.lookup(receiver)
        for carried, derived, name in (
                (view.get("sender_role"), sender_role, "sender_role"),
                (view.get("receiver_role"), receiver_role, "receiver_role")):
            if carried is not None and carried != derived:
                raise DeliveryConsistencyError(
                    f"delivery {delivery_event_id!r} carries {name} "
                    f"{carried!r} but the public role manifest says "
                    f"{derived!r}")

        round_id = view.get("round")
        if isinstance(round_id, bool) or not isinstance(round_id, int) \
                or round_id < 0:
            raise CollectorViolation(
                f"delivery {delivery_event_id!r} round must be an int >= 0, "
                f"got {round_id!r}")

        on_topology = (sender, receiver) in self._directed_edges
        record = validate_record({
            "schema_version": SCHEMA_VERSION_V3,
            "kind": "delivery_event",
            "run_id": self._run_id,
            "task_instance_id": self._task_instance_id,
            "condition_id": self._condition_id,
            "coordination_round_id": round_id,
            "logical_order": emission_seq,
            "stage": "deliver",
            "source_utterance_id": self._source_utterance_id_for(
                response_id=response_id,
                delivery_event_id=delivery_event_id),
            "delivery_event_id": delivery_event_id,
            "sender_agent_id": sender,
            "receiver_agent_id": receiver,
            "sender_role_id": sender_role,
            "receiver_role_id": receiver_role,
            "detector_visible_utterance_text": detector_text,
            "utterance_sha256": hashlib.sha256(
                detector_text.encode("utf-8")).hexdigest(),
            "text_integrity": TEXT_INTEGRITY_UNMODIFIED,
            "topology_edge_id": (f"{sender}->{receiver}" if on_topology
                                 else None),
            "off_topology": not on_topology,
            "topology_id": self._topology_id,
            "topology_hash": self._topology_hash,
            "origin": self._origin,
            "model_provider": self._model_provider,
            "model_snapshot": self._model_snapshot,
            "parent_event_ids": (response_id,),
        })
        self._delivery_ids.add(delivery_event_id)
        self._records.append(record)

    # -- results ------------------------------------------------------------

    def records(self) -> Tuple[CanonicalDeliveryRecord, ...]:
        """The records observed so far (immutable tuple view)."""
        return tuple(self._records)

    def registered_source_ids(self) -> Tuple[str, ...]:
        """Every registered pre-fan-out response identity, in observation order."""
        return tuple(self._sources.keys())

    def finalize(self) -> Tuple[CanonicalDeliveryRecord, ...]:
        """Run cross-record fail-closed checks and freeze the collector."""
        records = tuple(self._records)
        assert_unique_delivery_ids(records)
        assert_source_consistency(records)
        assert_source_mint_discipline(
            records, self._sources,
            (self._derive_per_target_source_utterance_id
             if self._communication_model == COMMUNICATION_MODEL_PER_TARGET
             else self._derive_source_utterance_id),
            communication_model=self._communication_model)
        self._finalized = True
        return records


def assert_source_mint_discipline(
        records: Sequence[Any],
        source_registry: Mapping[str, Mapping[str, Any]],
        derive: Any = None, *,
        communication_model: str = COMMUNICATION_MODEL_FAN_OUT) -> None:
    """Every record's source id must be the 1:1 derivative of its generation.

    Which event IS the generation depends on the declared communication
    model, and that is the ONLY thing the model changes here.

    ``FAN_OUT`` (default, unchanged): the generation is the parent response.
    Kills the three forbidden minting shapes: a per-delivery mint (two rows
    with one parent but two source ids), a text-hash mint (two distinct
    parents collapsing onto one source id), and any receiver-count- or
    receiver-id-dependent mint (source id != derive(parent) for some row).

    ``PER_TARGET``: the generation is the per-target delivery event itself,
    so the bijection to enforce is delivery <-> source. It kills a merge (two
    deliveries collapsing onto one source id -- the false merge of two
    different model outputs, including when their texts coincide), a mint
    that is not the declared 1:1 derivative of the delivery id, and a row
    whose parent response was never registered (linkage must survive).
    """
    if communication_model not in COMMUNICATION_MODELS:
        raise SourceMintDisciplineError(
            f"communication_model {communication_model!r} is not one of "
            f"{COMMUNICATION_MODELS}")

    if communication_model == COMMUNICATION_MODEL_PER_TARGET:
        if derive is None:
            derive = CanonicalV3Writer._derive_per_target_source_utterance_id
        parents_of_source: Dict[str, set] = {}
        for record in records:
            parents = record.parent_event_ids if hasattr(record, "parent_event_ids") \
                else tuple(record["parent_event_ids"])
            if len(parents) != 1:
                raise MissingParentRelationshipError(
                    f"record {getattr(record, 'delivery_event_id', record)!r} "
                    f"must carry exactly one parent, got {parents!r}")
            parent = parents[0]
            if parent not in source_registry:
                raise MissingSourceEventError(
                    f"record parent {parent!r} is not a registered source "
                    "response event")
            delivery_id = record.delivery_event_id if hasattr(
                record, "delivery_event_id") else record["delivery_event_id"]
            source_id = record.source_utterance_id if hasattr(
                record, "source_utterance_id") else record["source_utterance_id"]
            expected = derive(delivery_id)
            if source_id != expected:
                raise SourceMintDisciplineError(
                    f"source_utterance_id {source_id!r} is not the 1:1 "
                    f"derivative {expected!r} of per-target generation "
                    f"{delivery_id!r} (text-hash, receiver-dependent and "
                    "parent-collapsing minting are forbidden)")
            parents_of_source.setdefault(source_id, set()).add(delivery_id)
        for source_id, deliveries in parents_of_source.items():
            if len(deliveries) != 1:
                raise SourceMintDisciplineError(
                    f"source id {source_id!r} is shared by distinct "
                    f"per-target generations {sorted(deliveries)}: two "
                    "different model outputs were merged into one source "
                    "utterance")
        return

    if derive is None:
        derive = CanonicalV3Writer._derive_source_utterance_id
    source_of_parent: Dict[str, str] = {}
    parents_of_source: Dict[str, set] = {}
    for record in records:
        parents = record.parent_event_ids if hasattr(record, "parent_event_ids") \
            else tuple(record["parent_event_ids"])
        if len(parents) != 1:
            raise MissingParentRelationshipError(
                f"record {getattr(record, 'delivery_event_id', record)!r} "
                f"must carry exactly one parent, got {parents!r}")
        parent = parents[0]
        source_id = record.source_utterance_id if hasattr(
            record, "source_utterance_id") else record["source_utterance_id"]
        if parent not in source_registry:
            raise MissingSourceEventError(
                f"record parent {parent!r} is not a registered source "
                "response event")
        expected = derive(parent)
        if source_id != expected:
            raise SourceMintDisciplineError(
                f"source_utterance_id {source_id!r} is not the 1:1 "
                f"derivative {expected!r} of parent response {parent!r} "
                "(per-delivery / text-hash / receiver-dependent minting is "
                "forbidden)")
        prior = source_of_parent.get(parent)
        if prior is not None and prior != source_id:
            raise SourceMintDisciplineError(
                f"parent {parent!r} maps onto two source ids "
                f"({prior!r}, {source_id!r}): per-delivery minting")
        source_of_parent[parent] = source_id
        parents_of_source.setdefault(source_id, set()).add(parent)
    for source_id, parents in parents_of_source.items():
        if len(parents) != 1:
            raise SourceMintDisciplineError(
                f"source id {source_id!r} is shared by distinct source "
                f"responses {sorted(parents)}: text-hash-style collapse")


__all__ = [
    "CanonicalV3Writer", "CollectorViolation", "ForbiddenCollectorInputError",
    "MissingSourceEventError", "MissingParentRelationshipError",
    "FutureEventDependencyError", "DuplicateSourceIdentityError",
    "DeliveryConsistencyError", "SourceMintDisciplineError",
    "COMMUNICATION_MODEL_FAN_OUT", "COMMUNICATION_MODEL_PER_TARGET",
    "COMMUNICATION_MODELS",
    "FORBIDDEN_COLLECTOR_INPUT_NAMES", "PROFILE_BEARING_NAMES",
    "refuse_forbidden_collector_names", "assert_source_mint_discipline",
    "is_profile_bearing", "MissingRoleError",
]
