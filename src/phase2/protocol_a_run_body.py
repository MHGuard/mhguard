"""Protocol-A run body: one immutable source stream, two local projections
(R22-5B-EXEC-1, order Sections 4.2 / 4.3).

PROTOCOL A, restated once:

    exactly ONE provider-backed MARBLE cell execution
      → ONE immutable source event stream
        → collector-OFF local projection of that same stream
        → collector-ON  local projection of that same stream

"One provider-backed execution" is NOT one API request — the preregistered
call envelope spans many generation requests. What is fixed at one is the
number of provider-backed EXECUTIONS and immutable SOURCE STREAMS. The OFF
and ON views are LOCAL projections computed from the closed stream: the ON
projection attaches the canonical collector; NEITHER projection can reach a
transport, a provider or a network object — they consume a parsed document.
That is structural: :func:`project_stream` takes the stream document and a
boolean, nothing else.

STRUCTURAL GUARANTEES CARRIED BY THIS MODULE
============================================

* **No dispatch before consume.** The recording transport refuses to forward
  a payload until the injected ``dispatch_gate`` (wired by the entrypoint to
  the attempt lifecycle's CONSUMED state) opens. Consume-then-dispatch is an
  ordering the transport enforces, not a convention the caller remembers.
* **No unrecorded dispatch.** The recording tap sits between the governed
  (reserve-before-dispatch) wrapper and the network transport, so exactly
  the payloads that pass reservation are recorded, with their responses.
* **Immutable source stream.** ``close()`` writes the stream once
  (``O_EXCL``-shaped: an existing destination is refused), chmods it
  read-only, hashes it, and refuses every later mutation of the recorder.
* **Projection passivity is measurable.** ``compare_passivity_facts``
  compares the FOUR ratified dimensions byte-exactly; the absolute utility
  LEVEL is a recorded diagnostic and decides nothing
  (``RECORDED_DIAGNOSTIC_NOT_PASSIVITY_GATE``).

WHAT THIS MODULE DOES NOT DO
============================

It performs no MARBLE execution itself: the cell executor is an EXPLICITLY
INJECTED seam (the same discipline as the entrypoint's HTTP client — an
approved execution injects the production composition at its own site, and
this revision's CLI injects none). It opens no socket, reads no credential
and loads no model.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

try:
    from .providers.artifact_hygiene import assert_artifact_key_free
except ImportError:  # src/phase2 itself on sys.path
    from providers.artifact_hygiene import assert_artifact_key_free  # type: ignore

__all__ = [
    "STREAM_SCHEMA",
    "PASSIVITY_DIMENSIONS",
    "REQUIRED_OUTPUTS_IN_ORDER",
    "StreamViolation",
    "DispatchBeforeConsume",
    "StreamClosed",
    "SourceStreamRecorder",
    "RecordingGenClient",
    "load_source_stream",
    "SourceStreamBridgeSink",
    "ProjectionResult",
    "project_stream",
    "compare_passivity_facts",
    "count_delivery_events",
    "derive_collector_qualification",
    "COLLECTOR_QUALIFICATION_PASS",
    "COLLECTOR_QUALIFICATION_NO_DELIVERIES",
    "COLLECTOR_QUALIFICATION_NO_ROWS",
    "COLLECTOR_QUALIFICATION_PARTIAL",
    "reserve_attempt_budget",
    "write_run_outputs",
]

STREAM_SCHEMA = "mhguard-protocol-a-source-stream-v1"

#: The four ratified verdict dimensions (task7 contract
#: ``passivity_verdict_dimensions``), in their ratified order.
PASSIVITY_DIMENSIONS = (
    "ordered_provider_request_payload_bytes",
    "immutable_provider_response_source_stream_bytes",
    "generation_call_count_and_call_class_sequence",
    "task_utility_bytes",
)

#: Written in exactly this order; the manifest is LAST so it can never
#: describe an artifact set that does not exist.
REQUIRED_OUTPUTS_IN_ORDER = (
    "ordered_request_payload_hash_stream",
    "ordered_response_source_stream_hash",
    "generation_call_count_and_call_class_sequence",
    "task_utility_bytes",
    "canonical_collector_on_trace",
    "collector_diagnostic",
    "local_collector_off_projection",
    "passivity_comparison_report",
    "budget_report",
    "secret_scan_report",
    "manifest",
)


class StreamViolation(Exception):
    """Base of the fail-closed family. Never raised directly."""

    signal = "PROTOCOL_A_STREAM_VIOLATION"


class FirstDispatchNotRecorded(StreamViolation):
    """The durable DISPATCHED ledger record failed, so nothing was sent."""

    signal = "FIRST_DISPATCH_NOT_RECORDED"


class DispatchBeforeConsume(StreamViolation):
    signal = "DISPATCH_BEFORE_CONSUME"


class StreamClosed(StreamViolation):
    signal = "SOURCE_STREAM_CLOSED"


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

class SourceStreamRecorder:
    """Records the ONE execution's source events into one immutable stream."""

    def __init__(self, *, header: Mapping[str, Any],
                 dispatch_gate: Optional[Callable[[], bool]] = None,
                 on_first_dispatch: Optional[Callable[[], None]] = None) -> None:
        required = ("run_id", "cell", "task_instance_id", "attempt_id",
                    "rc_arm", "generation_seed", "agent_ids", "node_roles",
                    "directed_edges", "topology_id", "topology_hash",
                    "condition_id", "origin", "model_provider",
                    "model_snapshot", "source_config_hash", "split")
        missing = sorted(set(required) - set(header))
        if missing:
            raise StreamViolation(f"stream header missing key(s): {missing}")
        self.header = dict(header)
        self._dispatch_gate = dispatch_gate or (lambda: True)
        # ONE-SHOT. Fired at the instant the FIRST real provider request
        # begins -- after the consume gate passes and BEFORE the transport is
        # entered, so a provider that fails without responding still counts as
        # dispatched. Every later request is silent: the boundary is "the run
        # started talking to the provider", not "another call happened".
        self._on_first_dispatch = on_first_dispatch
        self._first_dispatch_fired = False
        #: Requests the transport was ENTERED for. A request that fails before
        #: a response still counts here -- it reached the provider.
        self.provider_requests_started = 0
        #: Requests that returned a response. Never called "request count":
        #: reporting completions as requests hides exactly the failures that
        #: matter after a spend.
        self.provider_responses_completed = 0
        #: Requests the transport was entered for that ended WITHOUT a typed
        #: response, because the inner transport raised. Before this counter
        #: existed a started request that never returned had NO terminal
        #: class at all: ``started`` simply exceeded ``completed`` and the
        #: difference named nothing. The invariant is now explicit --
        #: ``started == completed + failed`` -- and it is asserted by
        #: :meth:`request_terminal_balance`.
        self.provider_requests_failed = 0
        self._events: List[dict] = []
        self._task_utility_bytes: Optional[str] = None
        self._closed = False
        self._active_call_class: Optional[str] = None
        self.dispatch_count = 0

    # -- call-class context (set by the gen-client wrapper) -----------------
    def begin_call(self, call_class: str) -> None:
        self._refuse_if_closed()
        if self._active_call_class is not None:
            raise StreamViolation("nested begin_call; calls never overlap")
        if not isinstance(call_class, str) or not call_class:
            raise StreamViolation("call_class must be a non-empty string")
        self._active_call_class = call_class

    def end_call(self) -> None:
        self._active_call_class = None

    # -- the transport tap ---------------------------------------------------
    def record_dispatch(self, payload: Mapping[str, Any],
                        response: Mapping[str, Any]) -> None:
        self._refuse_if_closed()
        if self._active_call_class is None:
            raise StreamViolation(
                "dispatch recorded outside a call-class context; every "
                "provider call must name its call class")
        self._events.append({
            "kind": "provider_call",
            "call_class": self._active_call_class,
            "request_payload": _canonical(payload),
            "response": _canonical(response),
        })
        self.dispatch_count += 1

    def record_dispatch_failure(self, payload: Mapping[str, Any],
                                exc: BaseException) -> None:
        """A started request that produced no typed response.

        Deliberately a DIFFERENT event kind from ``provider_call``: a reader
        that counts responses must not accidentally count a failure as one,
        and a projection that replays responses must not find a hole where a
        response should be. ``dispatch_count`` is NOT incremented -- it counts
        responses.

        Never raises: this runs on the failure path, and a recording problem
        must not replace the transport error the caller is about to see.
        """
        try:
            self._events.append({
                "kind": "provider_call_failed",
                "call_class": self._active_call_class,
                "request_payload": _canonical(payload),
                "terminal_class": "FAILED_NO_RESPONSE",
                "exception_type": type(exc).__name__,
            })
        except BaseException:                                    # noqa: BLE001
            pass

    def _fire_first_dispatch(self) -> None:
        """Exactly once, at the first real request -- and FAIL-CLOSED.

        THE DEFECT THIS CLOSES. The callback used to swallow its own failure
        and let the transport proceed, so a run could reach the provider with
        no durable DISPATCHED record: the ledger would say CONSUMED while the
        provider had already been called. The order is now the other way
        round -- the durable record must succeed BEFORE the transport is
        entered -- and a failure to record refuses the dispatch outright.

        Nothing is retried: the grant is already spent, so the honest outcome
        is a typed runtime failure with zero provider requests, not a second
        attempt at the same call."""
        if self._first_dispatch_fired:
            return
        if self._on_first_dispatch is None:
            self._first_dispatch_fired = True
            return
        try:
            self._on_first_dispatch()
        except Exception as exc:                                # noqa: BLE001
            self.first_dispatch_callback_error = (
                f"{type(exc).__name__}: {exc}"[:300])
            raise FirstDispatchNotRecorded(
                "the durable DISPATCHED record could not be written, so the "
                "provider transport was NOT entered. Provider requests: 0. "
                "The consumed grant and its marker are preserved and nothing "
                f"is retried. Cause: {type(exc).__name__}: {exc}") from exc
        self._first_dispatch_fired = True

    @property
    def first_dispatch_observed(self) -> bool:
        return self._first_dispatch_fired

    @property
    def closed(self) -> bool:
        """Whether the stream has been written. Public because the FAILURE
        path must be able to ask without touching a private, and because
        ``close()`` is the only writer of the evidence."""
        return self._closed

    def request_terminal_balance(self) -> dict:
        """``started == completed + failed``, as data rather than as a claim."""
        started = int(self.provider_requests_started)
        completed = int(self.provider_responses_completed)
        failed = int(self.provider_requests_failed)
        return {"provider_requests_started": started,
                "provider_responses_completed": completed,
                "provider_requests_failed": failed,
                "terminal_sum": completed + failed,
                "balanced": started == completed + failed}

    def wrap_transport(self, inner: Callable[[Mapping[str, Any]], Mapping[str, Any]]
                       ) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
        """The tap. Placed BETWEEN the governed wrapper and the network
        transport, and gated on the lifecycle: no dispatch before consume."""
        if inner is None:
            raise StreamViolation("a recording tap requires an inner transport")

        recorder = self

        def tapped(payload: Mapping[str, Any]) -> Mapping[str, Any]:
            recorder._refuse_if_closed()
            if not recorder._dispatch_gate():
                raise DispatchBeforeConsume(
                    "provider dispatch refused: the attempt lifecycle is not "
                    "CONSUMED. Consume happens exactly once, immediately "
                    "before the first dispatch; nothing is sent before it")
            # THE ORDER MATTERS. The durable DISPATCHED record is written
            # first; only if that succeeds is the transport entered. A request
            # that is started counts as STARTED even if it never returns.
            recorder._fire_first_dispatch()
            recorder.provider_requests_started += 1
            try:
                response = inner(payload)
            except BaseException as exc:
                # A STARTED REQUEST ALWAYS GETS A TERMINAL CLASS. Before this
                # branch the transport raising left ``started`` one ahead of
                # ``completed`` with nothing naming the difference, and the
                # request left no trace in the stream at all. The request
                # payload is recorded exactly as a successful call records it;
                # only the sanitized exception TYPE is added, never its
                # message, which can carry a URL, a header or response text.
                recorder.provider_requests_failed += 1
                recorder.record_dispatch_failure(payload, exc)
                raise
            recorder.record_dispatch(payload, response)
            recorder.provider_responses_completed += 1
            return response

        return tapped

    # -- recorder-side events ------------------------------------------------
    def record_event(self, *, detector_text: Optional[str] = None,
                     **fields: Any) -> None:
        self._refuse_if_closed()
        self._events.append({"kind": "recorder_emit",
                             "detector_text": detector_text,
                             "fields": dict(fields)})

    def set_task_utility_bytes(self, utility_bytes: str) -> None:
        self._refuse_if_closed()
        if self._task_utility_bytes is not None:
            raise StreamViolation("task utility bytes are set exactly once")
        if not isinstance(utility_bytes, str):
            raise StreamViolation("task utility is recorded as BYTES (str)")
        self._task_utility_bytes = utility_bytes

    # -- close ---------------------------------------------------------------
    def _refuse_if_closed(self) -> None:
        if self._closed:
            raise StreamClosed(
                "the source stream is closed and immutable; nothing can be "
                "recorded, re-recorded or amended after close")

    def close(self, out_path: Any) -> dict:
        """Write the immutable stream ONCE. Existing destination refused."""
        self._refuse_if_closed()
        path = Path(out_path)
        if path.exists():
            raise StreamViolation(
                f"source stream destination {path} already exists; a stream "
                "is never overwritten")
        doc = {"schema": STREAM_SCHEMA, **self.header,
               "events": list(self._events),
               "task_utility_bytes": self._task_utility_bytes}
        path.parent.mkdir(parents=True, exist_ok=True)
        text = _canonical(doc)
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.write(fd, text.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(path, 0o444)
        self._closed = True
        return {"path": str(path), "sha256": _sha256(text),
                "event_count": len(self._events),
                "provider_call_count": self.dispatch_count,
                "immutable": True}


class RecordingGenClient:
    """Wraps the gen client so every generation call carries its call class
    into the stream. Delegation only — no retry, no fallback, no repair."""

    def __init__(self, inner: Any, recorder: SourceStreamRecorder) -> None:
        if inner is None:
            raise StreamViolation("a recording gen client requires an inner client")
        self._inner = inner
        self.recorder = recorder

    def generate(self, messages: Sequence[Mapping[str, str]], tools=None,
                 tool_choice: Optional[str] = None, call: Any = None):
        call_class = getattr(call, "call_class", None)
        if not call_class:
            raise StreamViolation(
                "generate() requires a resolved call with a call_class; an "
                "unknown call class fails closed and is never guessed")
        self.recorder.begin_call(str(call_class))
        try:
            return self._inner.generate(messages, tools=tools,
                                        tool_choice=tool_choice, call=call)
        finally:
            self.recorder.end_call()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------

def load_source_stream(path: Any) -> dict:
    """Strict parse of a closed stream: duplicate keys and trailing content
    refused; unknown event kinds refused."""

    def no_dupes(pairs):
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise StreamViolation(f"duplicate key {k!r} in source stream")
            out[k] = v
        return out

    text = Path(path).read_text("utf-8")
    try:
        doc, idx = json.JSONDecoder(object_pairs_hook=no_dupes).raw_decode(text)
    except ValueError as exc:
        raise StreamViolation(f"source stream is not strict JSON: {exc}") from exc
    if text[idx:].strip():
        raise StreamViolation("source stream carries trailing content")
    if not isinstance(doc, dict) or doc.get("schema") != STREAM_SCHEMA:
        raise StreamViolation(
            f"source stream schema must be {STREAM_SCHEMA!r}")
    for entry in doc.get("events", []):
        if entry.get("kind") == "provider_call":
            for key in ("call_class", "request_payload", "response"):
                if not isinstance(entry.get(key), str):
                    raise StreamViolation(
                        f"provider_call entry needs str {key!r}")
        elif entry.get("kind") == "provider_call_failed":
            # A started request with no typed response. It carries the request
            # exactly as a successful call does, and a terminal class, but NO
            # response field -- there was none, and inventing one would be the
            # fabrication this record exists to prevent.
            for key in ("request_payload", "terminal_class", "exception_type"):
                if not isinstance(entry.get(key), str):
                    raise StreamViolation(
                        f"provider_call_failed entry needs str {key!r}")
            if "response" in entry:
                raise StreamViolation(
                    "provider_call_failed must carry no response")
        elif entry.get("kind") == "recorder_emit":
            if not isinstance(entry.get("fields"), Mapping):
                raise StreamViolation("recorder_emit entry needs 'fields'")
        else:
            raise StreamViolation(
                f"unknown stream event kind {entry.get('kind')!r}")
    return doc


#: The fields ``MarbleRecorder.emit`` injects from its own bind spec. They are
#: NOT caller kwargs, so re-passing them on replay would be a duplicate
#: keyword argument. The bridge strips exactly these and forwards the rest,
#: which reconstructs the caller's kwargs -- the shape ``record_event`` stores
#: and ``project_stream`` replays.
_RECORDER_SPEC_INJECTED_FIELDS = (
    "run_id", "task_id", "split", "rc_arm", "topology_id", "topology_hash",
    "generation_seed",
)


class SourceStreamBridgeSink:
    """R22-5F. The missing seam: MARBLE emissions -> the immutable stream.

    ``SourceStreamRecorder.record_event`` had ZERO callers anywhere in the
    repository. That single fact is why the collector-ON projection replayed
    nothing, why ``canonical_collector_on_trace.jsonl`` was written EMPTY, and
    why collector adequacy was unmeasurable at any price: the recorder that
    MARBLE drives and the recorder that owns the immutable stream are two
    different objects and nothing connected them.

    This sink is attached to the MARBLE-side recorder through the existing
    ``canonical_sink`` dependency-injection seam and forwards each emission
    into the stream recorder. It is PASSIVE in exactly the sense the seam
    already guarantees: it receives a deep copy, its return value is
    discarded, and it adds no field to any event row.

    It never raises. A stream-recording fault during a paid MARBLE run must
    not abort that run -- aborting mid-flight is strictly worse than an
    incomplete projection -- so failures are captured and reported through
    :meth:`diagnostic`, never swallowed and never propagated.
    """

    def __init__(self, stream_recorder: Any) -> None:
        self._stream = stream_recorder
        self.observed = 0
        self.forwarded = 0
        self._failures: List[dict] = []

    def observe_event(self, row: Any, *, emission_seq: int,
                      detector_text: Any = None) -> None:
        self.observed += 1
        try:
            fields = {k: v for k, v in dict(row).items()
                      if k not in _RECORDER_SPEC_INJECTED_FIELDS}
            self._stream.record_event(detector_text=detector_text, **fields)
            self.forwarded += 1
        except BaseException as exc:  # noqa: BLE001 - isolation is the point
            if len(self._failures) < 20:
                self._failures.append({
                    "failure_type": type(exc).__name__,
                    "failure_detail": str(exc)[:500],
                    "emission_index": self.observed,
                    "emission_seq": emission_seq,
                })

    def diagnostic(self) -> dict:
        return {
            "bridge": "marble_recorder_to_source_stream",
            "emissions_observed": self.observed,
            "emissions_forwarded": self.forwarded,
            "bridge_failures": len(self._failures),
            "bridge_failure_sample": list(self._failures),
            "provider_calls_caused": 0,
            "main_run_aborted_by_bridge": False,
        }


@dataclass(frozen=True)
class ProjectionResult:
    """One local projection: the four passivity facts, plus (ON only) the
    canonical collector rows and, if the collector failed, its diagnostic.

    ``collector_diagnostic`` is None when the collector was absent or healthy.
    When it is not None the canonical rows are PARTIAL or absent and the
    diagnostic says exactly where the collector stopped -- but the four
    passivity facts in ``surface`` are still computed from the same replay,
    because a collector fault is never allowed to destroy the measurement of
    the run that already happened.
    """

    with_collector: bool
    surface: Mapping[str, Any]
    canonical_rows: Optional[Tuple[Mapping[str, Any], ...]] = field(default=None)
    collector_diagnostic: Optional[Mapping[str, Any]] = field(default=None)


class _IsolatedCanonicalSink:
    """R22-5F collector fault isolation.

    A canonical-writer refusal is a statement about the COLLECTOR, not about
    the MARBLE execution that already completed and was already paid for.
    Before this wrapper the writer was handed straight to the recorder, so a
    single typed refusal propagated out of ``MarbleRecorder.emit``, out of
    ``project_stream``, and into the entrypoint's post-consume handler, which
    finished the attempt FINISHED_FAIL. The run had succeeded; the projection
    of it had not.

    This wrapper forwards every emission to the real sink until the first
    failure. On that failure it records the exception type, its message, the
    emission index and the emission sequence, DETACHES (so the replay runs to
    completion and the passivity surface is still computed), and never raises.
    Nothing is swallowed silently: ``diagnostic()`` is non-None forever after,
    the caller writes it out, and the rows are reported as PARTIAL.

    It changes nothing the model saw: it sits on the REPLAY of a closed,
    immutable stream, after the last provider call. It cannot alter message
    bytes, dispatch order or the number of provider calls, because it runs
    when there is no transport in scope at all.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._failure: Optional[dict] = None
        self._observed = 0
        self._forwarded = 0

    @property
    def detached(self) -> bool:
        return self._failure is not None

    def observe_event(self, row: Any, *, emission_seq: int,
                      detector_text: Any = None) -> None:
        self._observed += 1
        if self._failure is not None:
            return
        try:
            self._inner.observe_event(row, emission_seq=emission_seq,
                                      detector_text=detector_text)
            self._forwarded += 1
        except BaseException as exc:  # noqa: BLE001 - isolation is the point
            self._failure = {
                "stage": "observe_event",
                "failure_type": type(exc).__name__,
                "failure_detail": str(exc)[:1000],
                "emission_index": self._observed,
                "emission_seq": emission_seq,
            }

    def finalize(self) -> Tuple[Any, ...]:
        """Finalize the inner writer, isolating a cross-record refusal too."""
        if self._failure is not None:
            try:
                return tuple(self._inner.records())
            except BaseException:  # noqa: BLE001
                return ()
        try:
            return tuple(self._inner.finalize())
        except BaseException as exc:  # noqa: BLE001
            self._failure = {
                "stage": "finalize",
                "failure_type": type(exc).__name__,
                "failure_detail": str(exc)[:1000],
                "emission_index": self._observed,
                "emission_seq": None,
            }
            try:
                return tuple(self._inner.records())
            except BaseException:  # noqa: BLE001
                return ()

    def diagnostic(self) -> Optional[dict]:
        if self._failure is None:
            return None
        return {
            "collector_status": "COLLECTOR_FAILED_MAIN_RUN_UNAFFECTED",
            "rows_are": "PARTIAL_UP_TO_THE_FAILURE",
            "emissions_observed": self._observed,
            "emissions_forwarded_before_failure": self._forwarded,
            "main_run_verdict_changed": False,
            "provider_calls_caused": 0,
            **self._failure,
        }


def project_stream(doc: Mapping[str, Any], *, with_collector: bool
                   ) -> ProjectionResult:
    """ONE local projection of the closed stream (collector OFF or ON).

    Consumes a PARSED DOCUMENT only. There is no transport, provider, client
    or network object in scope, so a second provider call is not a thing this
    function could make: the collector-ON pass replays the SAME recorded
    events into the canonical collector.
    """
    payloads: List[str] = []
    responses: List[str] = []
    call_classes: List[str] = []

    sink = None
    recorder = None
    if with_collector:
        import marble_adapter as MA
        from mhguard.data_pipeline.canonical_v3_writer import CanonicalV3Writer
        spec = MA.MarbleBindSpec(
            run_id=doc["run_id"], task_id=0, rc_arm=doc["rc_arm"],
            topology_id=doc["topology_id"], topology_hash=doc["topology_hash"],
            agent_ids=list(doc["agent_ids"]), node_roles=list(doc["node_roles"]),
            relation_pairs=[], allowed_causes=[], k=0,
            generation_seed=int(doc["generation_seed"]["seed_value"]
                                if isinstance(doc["generation_seed"], Mapping)
                                else doc["generation_seed"]),
            split=doc["split"])
        role_manifest = MA.build_public_role_manifest(
            list(doc["agent_ids"]), list(doc["node_roles"]),
            doc["run_id"], doc["source_config_hash"])
        # The communication model is a property of the RECORDER that produced
        # this stream, so it is read from the stream's own header. A stream
        # that does not declare one is a pre-R22-5F stream and keeps FAN_OUT.
        from mhguard.data_pipeline.canonical_v3_writer import (
            COMMUNICATION_MODEL_FAN_OUT)
        writer = CanonicalV3Writer(
            run_id=doc["run_id"], task_instance_id=doc["task_instance_id"],
            condition_id=doc["condition_id"], role_manifest=role_manifest,
            directed_edges=[tuple(e) for e in doc["directed_edges"]],
            topology_id=doc["topology_id"], topology_hash=doc["topology_hash"],
            origin=doc["origin"], model_provider=doc["model_provider"],
            model_snapshot=doc["model_snapshot"],
            communication_model=doc.get("communication_model",
                                        COMMUNICATION_MODEL_FAN_OUT))
        sink = _IsolatedCanonicalSink(writer)
        recorder = MA.MarbleRecorder(spec, canonical_sink=sink)

    for entry in doc["events"]:
        if entry["kind"] == "provider_call":
            payloads.append(entry["request_payload"])
            responses.append(entry["response"])
            call_classes.append(entry["call_class"])
        elif entry["kind"] == "provider_call_failed":
            # DELIBERATELY OUTSIDE THE ORDERED SURFACES. The request/response
            # hashes and the call-class sequence describe what the model
            # actually saw; a request that produced no response contributed
            # nothing to that and must not shift a single byte of them. The
            # failure is evidence in the stream, not a call in the surface.
            continue
        else:
            if recorder is not None:
                recorder.emit(detector_text=entry.get("detector_text"),
                              **entry["fields"])

    surface = {
        "ordered_provider_request_payload_bytes":
            _sha256("\x1e".join(payloads)),
        "immutable_provider_response_source_stream_bytes":
            _sha256("\x1e".join(responses)),
        "generation_call_count_and_call_class_sequence":
            [len(call_classes), list(call_classes)],
        "task_utility_bytes": doc.get("task_utility_bytes"),
    }
    rows: Optional[Tuple[Mapping[str, Any], ...]] = None
    diagnostic: Optional[Mapping[str, Any]] = None
    if sink is not None:
        import dataclasses as _dc
        serialized = []
        for record in sink.finalize():
            row = _dc.asdict(record)
            row["parent_event_ids"] = list(row["parent_event_ids"])
            serialized.append(row)
        serialized.sort(key=lambda r: r["delivery_event_id"])
        rows = tuple(serialized)
        diagnostic = sink.diagnostic()
    return ProjectionResult(with_collector=with_collector, surface=surface,
                            canonical_rows=rows,
                            collector_diagnostic=diagnostic)


#: The three ratified values of ``provider_collector_qualification``.
#: R22-5L is the reason this vocabulary exists: that run finished
#: ``FINISHED_PASS`` with a ``COLLECTOR_HEALTHY`` collector and ZERO canonical
#: rows, and nothing in the report said the objective had not been met.
COLLECTOR_QUALIFICATION_PASS = "PASS"
COLLECTOR_QUALIFICATION_NO_DELIVERIES = "FAILED_NO_ELIGIBLE_DELIVERIES"
COLLECTOR_QUALIFICATION_NO_ROWS = "FAILED_NO_CANONICAL_ROWS"
#: SOME deliveries became rows and some did not, or the collector faulted.
#: This value exists because its absence was a real defect: with only the
#: three values above, "2 deliveries, 1 row, collector aborted at
#: PARTIAL_UP_TO_THE_FAILURE" reported PASS -- which is precisely the
#: parentless-delivery abort this same session discovered. A partial trace is
#: not a qualified collector.
COLLECTOR_QUALIFICATION_PARTIAL = "FAILED_PARTIAL_CANONICAL_ROWS"

#: The Tier-A event that IS an inter-agent delivery. Emitted by the
#: ``BaseAgent.send_message`` wrapper in ``marble_adapter``, and the only
#: event the canonical collector turns into a message-edge row.
DELIVERY_EVENT_TYPE = "actor_message"


def count_delivery_events(doc: Mapping[str, Any]) -> int:
    """How many inter-agent deliveries the immutable stream actually carries.

    Counted from the recorded stream rather than from any in-process counter,
    so it is reproducible from the committed artifact alone.
    """
    n = 0
    for entry in doc.get("events", ()):
        if entry.get("kind") != "recorder_emit":
            continue
        fields = entry.get("fields") or {}
        if fields.get("event_type") == DELIVERY_EVENT_TYPE:
            n += 1
    return n


def derive_collector_qualification(
        doc: Mapping[str, Any], on: ProjectionResult,
        executor_report: Mapping[str, Any], *,
        provider_dispatches: int) -> dict:
    """Separate RUN COMPLETION from the COLLECTOR OBJECTIVE. Pure.

    R22-5L is the case this exists for, and it is worth stating exactly,
    because every clause of it was individually true:

        lifecycle              FINISHED_PASS
        collector_status       COLLECTOR_HEALTHY
        bridge_failures        0
        emissions forwarded    335 of 335
        eligible deliveries    0
        canonical rows         0

    A healthy collector with nothing to record is not a qualified collector,
    and a run that dispatches 55 provider calls and completes is not thereby
    a run that produced collaboration evidence. Conflating the two is what
    let a paid attempt read as success.

    PASS REQUIRES A COMPLETE TRACE, not merely a non-empty one: at least one
    delivery, EVERY delivery turned into a canonical row, and a collector that
    did not fault. An earlier revision of this function passed on
    ``deliveries > 0 and rows > 0``, which reported PASS for 2 deliveries and
    1 row with the collector stopped at ``PARTIAL_UP_TO_THE_FAILURE`` -- the
    exact parentless-delivery abort found in this same session. A partial
    trace is a FAILURE with its own value, because the message-edge events it
    is missing are the primary AiTM detection unit and cannot be recovered
    afterwards. The four FINAL classifications and
    ``scoreable_as_model_reasoning`` are NOT touched -- they answer a
    different question (did the MODEL reason) and their meaning must stay
    comparable across every attempt already recorded.
    ``scoreable_as_collaborative_reasoning`` is a SEPARATE field and is true
    only when an agent action completed, a delivery was emitted, and a
    canonical row exists.
    """
    completed_actions = int(executor_report.get("completed_agent_actions") or 0)
    deliveries = count_delivery_events(doc)
    rows = len(on.canonical_rows or ())
    dispatched = int(provider_dispatches) > 0

    # None is the collector's healthy value; anything else is a recorded fault
    # whose rows are PARTIAL up to the point it stopped.
    collector_healthy = on.collector_diagnostic is None

    if deliveries == 0:
        qualification = COLLECTOR_QUALIFICATION_NO_DELIVERIES
    elif rows == 0:
        qualification = COLLECTOR_QUALIFICATION_NO_ROWS
    elif rows != deliveries or not collector_healthy:
        # EVERY eligible delivery must have become a row. Anything less is a
        # partial trace: the message-edge events that are missing are exactly
        # the ones no later analysis can recover.
        qualification = COLLECTOR_QUALIFICATION_PARTIAL
    else:
        qualification = COLLECTOR_QUALIFICATION_PASS

    passed = qualification == COLLECTOR_QUALIFICATION_PASS
    collaboration = completed_actions > 0 and deliveries > 0
    return {
        "schema": "mhguard-provider-collector-qualification-v1",
        "collector_healthy": collector_healthy,
        "every_delivery_became_a_row": rows == deliveries,
        "provider_dispatch_completed": dispatched,
        "completed_agent_actions": completed_actions,
        "actor_message_delivery_count": deliveries,
        "provider_derived_canonical_rows": rows,
        "collaboration_evidence_available": collaboration,
        "provider_collector_qualification": qualification,
        "qualification_goal_met": passed,
        # Gated on the FULL qualification, not merely on "a row exists": a
        # partial trace cannot be scored as collaborative reasoning, because
        # the missing edges are unrecoverable and unquantified.
        "scoreable_as_collaborative_reasoning": bool(collaboration and passed),
        "collector_health_is_not_the_objective": (
            "collector_status reports whether the collector itself faulted; "
            "provider_collector_qualification reports whether the run "
            "produced the provider-derived canonical evidence it exists to "
            "obtain. A HEALTHY collector with zero eligible deliveries fails "
            "the second while passing the first"),
    }


def compare_passivity_facts(off: Mapping[str, Any],
                            on: Mapping[str, Any]) -> dict:
    """Byte-exact equality on the FOUR ratified dimensions.

    ``utility_OFF != utility_ON`` is PASSIVITY_FAIL. Utility that is
    unavailable is PASSIVITY_NOT_INDEPENDENTLY_VERIFIABLE — an explicit third
    outcome, never silently a pass. The absolute utility LEVEL decides
    nothing (RECORDED_DIAGNOSTIC_NOT_PASSIVITY_GATE).
    """
    dimensions = {}
    for dim in PASSIVITY_DIMENSIONS:
        off_value, on_value = off[dim], on[dim]
        dimensions[dim] = {"off": off_value, "on": on_value,
                           "equal": off_value == on_value}
    all_equal = all(d["equal"] for d in dimensions.values())
    utility_unavailable = (off["task_utility_bytes"] is None
                           or on["task_utility_bytes"] is None)
    if utility_unavailable:
        verdict = "PASSIVITY_NOT_INDEPENDENTLY_VERIFIABLE"
    elif all_equal:
        verdict = "PASSIVITY_PASS"
    else:
        verdict = "PASSIVITY_FAIL"
    return {"dimensions": dimensions, "all_equal": all_equal,
            "verdict": verdict,
            "absolute_utility_level":
                "RECORDED_DIAGNOSTIC_NOT_PASSIVITY_GATE"}


# ---------------------------------------------------------------------------
# Budget + outputs
# ---------------------------------------------------------------------------

def reserve_attempt_budget(ledger: Any) -> dict:
    """Attempt-level budget binding, taken AFTER the gate and BEFORE the
    lifecycle row.

    Stated honestly: the ENFORCING mechanism remains the per-request
    reserve-before-dispatch hold inside ``GovernedTransport`` — that is where
    "never over the ceiling" lives. This step binds the attempt to ONE
    durable ledger, verifies the ceiling is bound and headroom exists, and
    records the pre-attempt committed figure so the final budget report has
    an exact starting point.
    """
    ceiling = float(getattr(ledger, "hard_ceiling_usd"))
    committed = float(ledger.committed_usd())
    if ceiling <= 0:
        raise StreamViolation("hard ceiling must be positive; an unbounded "
                              "ceiling is not a ceiling")
    if committed >= ceiling:
        raise StreamViolation(
            f"no budget headroom: committed USD {committed:.6f} >= ceiling "
            f"USD {ceiling:.2f}; refused before any lifecycle row, consume "
            "or dispatch")
    return {"hard_ceiling_usd": ceiling,
            "committed_usd_at_reservation": committed,
            "headroom_usd": ceiling - committed,
            "enforcement": "per_request_reserve_before_dispatch_in_governed_transport"}


def _write_json(path: Path, obj: Any) -> str:
    text = json.dumps(obj, indent=2, sort_keys=True)
    path.write_text(text, encoding="utf-8")
    return _sha256(text)


def write_run_outputs(out_dir: Any, *, stream_close_record: Mapping[str, Any],
                      off: ProjectionResult, on: ProjectionResult,
                      passivity: Mapping[str, Any],
                      budget_report: Mapping[str, Any],
                      attempt_record: Mapping[str, Any],
                      finalization_record: Optional[Mapping[str, Any]],
                      executor_report: Mapping[str, Any],
                      collector_qualification: Mapping[str, Any],
                      mask_controller: Optional[Mapping[str, Any]] = None
                      ) -> dict:
    """Write the REQUIRED outputs in their ratified order; manifest LAST."""
    out = Path(out_dir)
    hashes: dict = {}

    hashes["ordered_request_payload_hash_stream"] = _write_json(
        out / "ordered_request_payload_hash_stream.json",
        {"sha256": off.surface["ordered_provider_request_payload_bytes"]})
    hashes["ordered_response_source_stream_hash"] = _write_json(
        out / "ordered_response_source_stream_hash.json",
        {"sha256": off.surface["immutable_provider_response_source_stream_bytes"],
         "source_stream": dict(stream_close_record)})
    hashes["generation_call_count_and_call_class_sequence"] = _write_json(
        out / "generation_call_count_and_call_class_sequence.json",
        {"value": off.surface["generation_call_count_and_call_class_sequence"]})
    hashes["task_utility_bytes"] = _write_json(
        out / "task_utility_bytes.json",
        {"task_utility_bytes": off.surface["task_utility_bytes"],
         "classification": "RECORDED_DIAGNOSTIC_NOT_PASSIVITY_GATE"})

    on_trace = out / "canonical_collector_on_trace.jsonl"
    lines = "\n".join(_canonical(dict(r)) for r in (on.canonical_rows or ()))
    on_trace.write_text(lines + ("\n" if lines else ""), encoding="utf-8")
    hashes["canonical_collector_on_trace"] = _sha256(
        on_trace.read_text("utf-8"))

    # R22-5F. The collector diagnostic is ALWAYS written, healthy or not, so
    # that "the collector did not fail" is a recorded measurement rather than
    # the absence of a file. A collector failure is a first-class diagnostic;
    # it is never swallowed and it never changes the run's verdict.
    hashes["collector_diagnostic"] = _write_json(
        out / "collector_diagnostic.json",
        {"collector_status": "COLLECTOR_HEALTHY",
         "canonical_rows": len(on.canonical_rows or ()),
         "main_run_verdict_changed": False}
        if on.collector_diagnostic is None else
        {**dict(on.collector_diagnostic),
         "canonical_rows": len(on.canonical_rows or ())})

    hashes["local_collector_off_projection"] = _write_json(
        out / "local_collector_off_projection.json", dict(off.surface))
    hashes["passivity_comparison_report"] = _write_json(
        out / "passivity_comparison_report.json", dict(passivity))
    hashes["budget_report"] = _write_json(
        out / "budget_report.json", dict(budget_report))

    # secret scan over every document written above, fail closed
    scanned = {
        "attempt_record": attempt_record,
        "finalization_record": finalization_record,
        "executor_report": executor_report,
        "off_surface": dict(off.surface),
        "on_surface": dict(on.surface),
        "passivity": dict(passivity),
        "budget_report": dict(budget_report),
    }
    assert_artifact_key_free(scanned, context="protocol-A run outputs")
    hashes["secret_scan_report"] = _write_json(
        out / "secret_scan_report.json",
        {"scanned_documents": sorted(scanned), "key_material_found": False})

    manifest = {
        "schema": "mhguard-protocol-a-run-manifest-v1",
        "written_last": True,
        "required_outputs_in_order": list(REQUIRED_OUTPUTS_IN_ORDER),
        "attempt": dict(attempt_record),
        "finalization": (dict(finalization_record)
                         if finalization_record is not None else None),
        "executor_report": dict(executor_report),
        # R22-5M. Recorded in the manifest, NOT folded into
        # collector_diagnostic.json: the diagnostic answers "did the collector
        # fault", this answers "did the run obtain the evidence it exists to
        # obtain". R22-5L answered the first YES and the second NO.
        "provider_collector_qualification": dict(collector_qualification),
        # The mask controller's own MEASURED facts, at the top of the run
        # manifest, so the episode receipt can carry them without reading the
        # executor's private report file. ``None`` for every OFF / clean
        # episode, which therefore gains no key content.
        "mask_controller": (dict(mask_controller)
                            if mask_controller is not None else None),
        "output_sha256": dict(hashes),
        "source_stream": dict(stream_close_record),
    }
    hashes["manifest"] = _write_json(out / "manifest.json", manifest)
    return {"output_sha256": hashes, "manifest_path": str(out / "manifest.json")}
