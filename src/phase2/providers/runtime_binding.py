"""Provider runtime binding — NEW successor module (Phase-2 order Section 10).

Wires the Section-F provider interface into the EXISTING ``gen_client`` seam
without touching one byte of the runtime TCB.

The seam already exists and is deliberately duck-typed: ``RealMarbleBinding``
takes an injected ``gen_client`` (``src/phase2/marble_adapter.py:277-289``) and
calls exactly two things on it —
``gen_client.generate(messages, tools=…, tool_choice=…, call=…)`` (:329-331)
whose result it reads as ``r.text`` / ``r.tool_call`` / ``r.prompt_tokens`` /
``r.completion_tokens`` / ``r.latency_s`` / ``r.gpu_peak_alloc_gb`` /
``r.rendered_prompt_sha256`` (:335-340, :358) — and ``gen_client.manifest()``
(runner ``:880``), under a ``with`` block (runner ``:804-806``).

:class:`ProviderGenClient` implements exactly that surface over a
:class:`~phase2.providers.base.GenerationProvider`. Nothing in
``marble_adapter.py``, ``generation_rpc.py``, the runner, the verifier or any
other hash-bound program is edited, imported for effect, or wrapped: the
successor path is chosen by INJECTING this object where the concrete
``GenerationClient`` is injected today, which is a successor-release decision,
not a code default.

**Stage gate — MockProvider only.** ``ENABLED_PROVIDERS_THIS_STAGE`` is
``{"mock"}``. Binding an API or local-HF provider raises
:class:`ProviderStageNotEnabled`. Enabling either is its own user-approved step
(contract Section 8: DECISION node → runtime-TCB membership v2 → successor
verifier check set → regenerated release chain → cost approval).

**Scientific response evidence.** For a SCIENTIFIC profile every response must
carry: ``request_id`` (echoed), the exact ``model_snapshot``, ``finish_reason``,
``prompt_tokens``, ``completion_tokens``, effective parameters where observable,
the ``call_class``, and the request payload hash. Nothing missing is ever
accepted, but WHICH refusal fires depends on the layer that notices first, and
an earlier claim that a single code covers all four cases was imprecise. The
measured matrix is :data:`EVIDENCE_DENIAL_MATRIX` below, pinned by fixtures:

* a response that does not ECHO the request id, and a response whose model
  differs from the pinned snapshot, never reach the evidence gate at all —
  :class:`~phase2.providers.base.GenerationProvider.generate` converts them
  into an error response, so this module raises :class:`ProviderRunBlocked`
  with ``reason_code="PROVIDER_ERROR"`` and ``error_category`` of
  ``"malformed_response"`` / ``"snapshot_mismatch"``;
* an ``ok`` response missing per-request EVIDENCE — absent usage, a
  ``provider_reported`` source with null counts, an empty ``finish_reason`` —
  raises :class:`BlockedMissingProviderEvidence` with
  ``reason_code="BLOCKED_MISSING_PROVIDER_EVIDENCE"`` and the missing field
  names.

Both are structured BLOCKED outcomes: never a retry, never a downgrade, never
a zero. Absent token usage is recorded as ``usage_source='absent'`` with
``None`` counts (gap-audit finding **i**), and under a SCIENTIFIC profile that
absence is itself missing evidence.

**Keys.** This module reads no environment variable, holds no key, and writes
none into any artifact; every artifact it emits is scanned fail-closed by
``artifact_hygiene`` before it is returned.

No network, no model load, no subprocess, no cost.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

try:  # imported as phase2.providers.runtime_binding (src/ on sys.path)
    from ..call_parameters import ResolvedCall, matrix_sha256
except ImportError:  # pragma: no cover - src/phase2 itself on sys.path
    from call_parameters import ResolvedCall, matrix_sha256  # type: ignore

from .artifact_hygiene import assert_artifact_key_free
from .base import GenerationProvider
from .contract import (GenerationRequest, GenerationResponse,
                       ProviderContractViolation, build_request, Message)
from .profiles import ModelProfile
from .usage_accounting_v2 import UsageLedgerV2, UsageObservation

#: Providers a caller may bind UNCONDITIONALLY in this stage. Mock only, by
#: order. R22-5B1 deliberately did NOT add "openai" here: doing so would be
#: exactly the global, unconditional provider switch that the R22-5B1-R order
#: Section 7.1 forbids, and it would grant network capability repository-wide
#: by flipping one constant. This set is therefore UNCHANGED and still
#: frozenset({"mock"}); openai permission is profile-gated below.
ENABLED_PROVIDERS_THIS_STAGE = frozenset({"mock"})

#: Providers that may be bound ONLY when the bound profile itself authorises
#: them, checked per binding by :func:`provider_binding_permitted`. Membership
#: here grants NOTHING on its own -- it only makes a provider *eligible to be
#: gated*, which is why adding a name here is not equivalent to enabling it.
PROFILE_GATED_PROVIDERS = frozenset({"openai"})

#: An exact dated snapshot ends in -YYYY-MM-DD. A bare alias such as
#: "gpt-4o-mini" is a config error (profiles.py:201-203) because the model
#: behind an alias can change without notice, so an alias can never satisfy the
#: snapshot pin.
_DATED_SNAPSHOT_SUFFIX = re.compile(r".+-\d{4}-\d{2}-\d{2}$")


def provider_binding_permitted(provider_name: str,
                               profile: "ModelProfile") -> bool:
    """Is this provider bindable, given THIS profile?

    Permission is a property of a validated, versioned profile -- never a
    global flag. The conjunction below is deliberately strict: a profile must
    declare the same provider, be enabled, be scientific-eligible, pin an exact
    dated snapshot and declare no fallback. Any one of those failing is a
    refusal, so an "openai" binding cannot be obtained by editing a single
    constant, and cannot be obtained at all over a profile that does not
    already describe the ratified scientific path.
    """
    if provider_name in ENABLED_PROVIDERS_THIS_STAGE:
        return True
    if provider_name not in PROFILE_GATED_PROVIDERS:
        return False
    snapshot = profile.model_snapshot
    return bool(
        profile.provider == provider_name
        and not profile.disabled
        and profile.scientific_result_eligible
        and not profile.fallback_declared
        and snapshot
        and _DATED_SNAPSHOT_SUFFIX.match(str(snapshot))
    )

#: Providers that could ever back a scientific-eligible profile. A mock never
#: can: it fabricates text and reports no usage, so a "scientific result" from
#: it would be a fabricated measurement, not a weak one.
SCIENTIFIC_ELIGIBLE_PROVIDERS = frozenset({"openai"})

EVIDENCE_POLICY_SCIENTIFIC = "scientific"
EVIDENCE_POLICY_ENGINEERING_ONLY = "engineering_only"
EVIDENCE_POLICIES = (EVIDENCE_POLICY_SCIENTIFIC, EVIDENCE_POLICY_ENGINEERING_ONLY)

#: The scientific response fields the order requires, by NAME, so a test can
#: assert the list rather than trust the implementation.
REQUIRED_SCIENTIFIC_RESPONSE_FIELDS = (
    "request_id",
    "model_snapshot",
    "finish_reason",
    "prompt_tokens",
    "completion_tokens",
    "effective_parameters_where_observable",
    "call_class",
    "request_payload_sha256",
)


class ProviderStageNotEnabled(RuntimeError):
    """The provider is not enabled at this stage (mock-only wiring)."""


class ProviderEligibilityError(RuntimeError):
    """The provider cannot back the requested evidence policy."""


class ProviderRunBlocked(RuntimeError):
    """Structured BLOCKED outcome (MD-F3). Never a retry, never a fallback."""

    def __init__(self, blocked: Mapping[str, Any]) -> None:
        self.blocked = dict(blocked)
        super().__init__(
            f"BLOCKED {self.blocked.get('reason_code')}: "
            f"{self.blocked.get('reason')}")


class BlockedMissingProviderEvidence(ProviderRunBlocked):
    """A SCIENTIFIC-profile response lacked required provider evidence."""

    REASON_CODE = "BLOCKED_MISSING_PROVIDER_EVIDENCE"


#: Which layer refuses which defect, and with which codes. Machine-readable so
#: a report cannot claim one code covers every case (repair-pass correction);
#: every row is pinned by a fixture that drives the real ``generate``.
EVIDENCE_DENIAL_MATRIX: Mapping[str, Mapping[str, Any]] = {
    "request_id_not_echoed": {
        "refused_by": "phase2.providers.base.GenerationProvider.generate",
        "exception": "ProviderRunBlocked",
        "reason_code": "PROVIDER_ERROR",
        "error_category": "malformed_response",
        "reaches_evidence_gate": False,
    },
    "model_snapshot_mismatch": {
        "refused_by": "phase2.providers.base.GenerationProvider.generate",
        "exception": "ProviderRunBlocked",
        "reason_code": "PROVIDER_ERROR",
        "error_category": "snapshot_mismatch",
        "reaches_evidence_gate": False,
    },
    "usage_absent": {
        "refused_by": "ProviderGenClient.generate (scientific evidence gate)",
        "exception": "BlockedMissingProviderEvidence",
        "reason_code": BlockedMissingProviderEvidence.REASON_CODE,
        "error_category": None,
        "reaches_evidence_gate": True,
    },
    "reported_source_with_null_counts": {
        "refused_by": "ProviderGenClient.generate (scientific evidence gate)",
        "exception": "BlockedMissingProviderEvidence",
        "reason_code": BlockedMissingProviderEvidence.REASON_CODE,
        "error_category": None,
        "reaches_evidence_gate": True,
    },
    "finish_reason_missing": {
        "refused_by": "ProviderGenClient.generate (scientific evidence gate)",
        "exception": "BlockedMissingProviderEvidence",
        "reason_code": BlockedMissingProviderEvidence.REASON_CODE,
        "error_category": None,
        "reaches_evidence_gate": True,
    },
}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def missing_scientific_evidence(request: GenerationRequest,
                                response: GenerationResponse) -> tuple[str, ...]:
    """Which required scientific fields this response fails to evidence.

    Report-only; :meth:`ProviderGenClient.generate` is what fails closed on it.
    Absence of usage is missing evidence EVEN IF the numbers would be zero:
    ``usage_source='absent'`` and a genuine provider-reported zero are different
    facts and are never collapsed (gap-audit finding **i**).
    """
    missing: list[str] = []
    if not isinstance(response.request_id, str) or not response.request_id:
        missing.append("request_id")
    elif response.request_id != request.request_id:
        missing.append("request_id")
    if not isinstance(response.model_snapshot, str) or not response.model_snapshot:
        missing.append("model_snapshot")
    if not isinstance(response.finish_reason, str) or not response.finish_reason:
        missing.append("finish_reason")
    if response.usage_source not in ("provider_reported", "locally_computed"):
        missing.extend(["prompt_tokens", "completion_tokens"])
    else:
        if response.prompt_tokens is None:
            missing.append("prompt_tokens")
        if response.completion_tokens is None:
            missing.append("completion_tokens")
    if response.parameter_observability == "verified":
        if (response.effective_max_output_tokens is None
                or response.effective_temperature is None):
            missing.append("effective_parameters_where_observable")
    elif response.parameter_observability == "provider_unobservable":
        # Unobservable is an ACCEPTABLE state (MD-F2); fabricating equality is
        # not, and the contract dataclass already refuses that. What must never
        # be missing is the observability marker itself.
        pass
    else:  # pragma: no cover - contract dataclass rejects other values
        missing.append("effective_parameters_where_observable")
    if not isinstance(request.call_class, str) or not request.call_class:
        missing.append("call_class")
    if (not isinstance(request.metadata.rendered_prompt_sha256, str)
            or len(request.metadata.rendered_prompt_sha256) != 64):
        missing.append("request_payload_sha256")
    # Preserve declaration order, de-duplicated.
    ordered = [f for f in REQUIRED_SCIENTIFIC_RESPONSE_FIELDS if f in missing]
    return tuple(ordered)


@dataclass(frozen=True)
class ProviderGenResponse:
    """The seam's response object.

    The first eight fields are exactly the surface
    ``marble_adapter.RealMarbleBinding._generate`` reads (``:335-340``, ``:358``)
    and are named identically to ``generation_rpc.GenResponse``, so the seam is
    satisfied by shape. Everything after them is successor evidence that the old
    ``GenResponse`` could not carry.
    """

    # --- GenResponse-compatible surface (do not rename) -------------------
    text: str
    tool_call: dict | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_s: float | None
    gpu_peak_alloc_gb: float | None
    rendered_prompt_sha256: str
    finish_status: str
    # --- successor evidence ------------------------------------------------
    request_id: str
    provider: str
    model_snapshot: str
    provider_request_id: str | None
    call_class: str
    request_payload_sha256: str
    messages_sha256: str
    n_messages: int
    usage_source: str
    usage_reported: bool
    parameter_observability: str
    effective_max_output_tokens: int | None
    effective_temperature: float | None
    effective_top_p: float | None
    parameter_mismatch: bool
    finish_reason: str
    cap_reached: bool
    error_category: str | None
    retry_count: int
    fallback_used: bool
    scientific_result_eligible: bool

    def to_record(self) -> dict:
        return asdict(self)


class ProviderGenClient:
    """``gen_client``-shaped adapter over a :class:`GenerationProvider`.

    Construction binds ONE provider and ONE profile; there is no second
    provider slot, no retry loop and no fallback reference anywhere in this
    class, exactly as the base provider guarantees for the transport.
    """

    SCHEMA = "mhguard-provider-gen-client-v1"

    def __init__(self, provider: GenerationProvider, *,
                 evidence_policy: str | None = None,
                 usage_ledger: UsageLedgerV2 | None = None,
                 run_id: str = "",
                 request_id_prefix: str = "req") -> None:
        if not isinstance(provider, GenerationProvider):
            raise ProviderContractViolation(
                "provider must be a GenerationProvider instance")
        profile: ModelProfile = provider.profile
        if not provider_binding_permitted(provider.provider_name, profile):
            raise ProviderStageNotEnabled(
                f"provider {provider.provider_name!r} is not enabled at this "
                f"stage (unconditionally enabled: "
                f"{sorted(ENABLED_PROVIDERS_THIS_STAGE)}; profile-gated: "
                f"{sorted(PROFILE_GATED_PROVIDERS)}). A profile-gated provider "
                f"requires a profile that declares the same provider, is not "
                f"disabled, is scientific-eligible, pins an EXACT DATED "
                f"snapshot and declares no fallback; profile "
                f"{profile.profile_id!r} does not. Enabling another provider "
                "is a user-approved DECISION node + runtime-TCB membership v2 "
                "+ successor verifier checks + a regenerated release chain + "
                "cost approval — never a default")
        if profile.provider != provider.provider_name:
            raise ProviderContractViolation(
                f"profile {profile.profile_id!r} declares provider "
                f"{profile.provider!r} but the bound provider is "
                f"{provider.provider_name!r}: no silent cross-provider routing")

        if evidence_policy is None:
            evidence_policy = (EVIDENCE_POLICY_SCIENTIFIC
                               if profile.scientific_result_eligible
                               else EVIDENCE_POLICY_ENGINEERING_ONLY)
        if evidence_policy not in EVIDENCE_POLICIES:
            raise ProviderContractViolation(
                f"evidence_policy {evidence_policy!r} not in {EVIDENCE_POLICIES}")
        if evidence_policy == EVIDENCE_POLICY_SCIENTIFIC:
            if provider.provider_name not in SCIENTIFIC_ELIGIBLE_PROVIDERS:
                raise ProviderEligibilityError(
                    f"provider {provider.provider_name!r} can never produce a "
                    "scientific result: its text is fabricated and it reports "
                    "no provider usage. The Llama/local profile is engineering-"
                    "only by D5 and the mock is a test double — a scientific "
                    "profile requires an API provider under its own approval")
            if not profile.scientific_result_eligible:
                raise ProviderEligibilityError(
                    f"profile {profile.profile_id!r} declares "
                    "scientific_result_eligible: false; a scientific evidence "
                    "policy cannot be asserted over it")

        self.provider = provider
        self.profile = profile
        self.evidence_policy = evidence_policy
        self.scientific_result_eligible = (
            evidence_policy == EVIDENCE_POLICY_SCIENTIFIC
            and profile.scientific_result_eligible)
        self.usage_ledger = usage_ledger
        self.run_id = run_id
        self._prefix = request_id_prefix
        self._n = 0
        self.transcript: list[dict] = []
        self.blocked: list[dict] = []

    # -- context-manager shape (runner uses `with GenerationClient(...)`) ---
    def __enter__(self) -> "ProviderGenClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """No subprocess, no socket, no model: nothing to release. Present so
        the object drops into the existing `with` shape."""
        return None

    # -- the one generation path -------------------------------------------
    def generate(self, messages: Sequence[Mapping[str, str]], tools=None,
                 tool_choice: str | None = None,
                 call: ResolvedCall | None = None) -> ProviderGenResponse:
        """Same signature as ``generation_rpc.GenerationClient.generate``.

        ``call`` is the already-resolved :class:`ResolvedCall` the adapter
        computes from the audited matrix. It is REQUIRED: without it the call
        class is unknown, and guessing generation parameters is the one thing
        ``call_parameters.resolve`` exists to prevent.
        """
        if call is None:
            raise ProviderContractViolation(
                "call (call_parameters.ResolvedCall) is required: an unknown "
                "call class fails closed and is never guessed")
        msg_list = list(messages or [])
        if not msg_list:
            raise ProviderContractViolation(
                "messages must be a non-empty list; an empty prompt is never "
                "sent")
        typed: list[Message] = []
        for m in msg_list:
            if not isinstance(m, Mapping) or "role" not in m or "content" not in m:
                raise ProviderContractViolation(
                    "each message must be a mapping with 'role' and 'content'")
            # EVIDENCE_FIRST_DELIBERATION_V2: typed tool messages pass through
            # unchanged. A plain role/content message is converted exactly as
            # before (content coerced to str); a None content is kept ONLY on
            # an assistant message that carries tool_calls (the contract
            # dataclass refuses every other None), and the tool fields are
            # carried by value -- never flattened to "None" strings.
            tool_calls = m.get("tool_calls")
            tool_call_id = m.get("tool_call_id")
            content = m["content"]
            if content is None and tool_calls:
                typed_content = None
            else:
                typed_content = str(content)
            typed.append(Message(
                role=str(m["role"]), content=typed_content,
                tool_calls=(tuple(dict(c) for c in tool_calls)
                            if tool_calls else None),
                tool_call_id=(str(tool_call_id) if tool_call_id is not None
                              else None)))

        self._n += 1
        request_id = f"{self._prefix}-{self._n:06d}"
        request = build_request(
            request_id=request_id,
            call_class=call.call_class,
            model_profile_id=self.profile.profile_id,
            messages=typed,
            requested_max_output_tokens=call.max_new_tokens,
            requested_temperature=call.temperature,
            requested_top_p=call.top_p,
            tools=tools,
            tool_choice=tool_choice,
            prompt_text_retained=False)

        # The request payload hash is computed from the payload the provider
        # itself builds, so what is hashed is what would be transported. The
        # payload is scanned fail-closed first: a payload carrying key-shaped
        # material must never be hashed into an artifact and sent.
        payload = self.provider.build_payload(request)
        assert_artifact_key_free(payload, context="provider request payload")
        request_payload_sha256 = _sha256_hex(canonical_json(payload))

        response = self.provider.generate(request)
        entry = self._transcript_entry(request, response, call,
                                       request_payload_sha256, len(typed))
        self.transcript.append(entry)

        if response.finish_status != "ok":
            blocked = {
                "status": "BLOCKED",
                "reason_code": "PROVIDER_ERROR",
                "error_category": response.error_category,
                "request_id": request_id,
                "call_class": call.call_class,
                "profile_id": self.profile.profile_id,
                "retry_count": response.retry_count,
                "fallback_used": response.fallback_used,
                "reason": (
                    f"provider returned finish_status='error' with "
                    f"error_category={response.error_category!r}; under this "
                    "contract that is a structured BLOCKED outcome — never a "
                    "retry, never a downgrade, never a substitution"),
            }
            self.blocked.append(blocked)
            raise ProviderRunBlocked(blocked)

        if self.evidence_policy == EVIDENCE_POLICY_SCIENTIFIC:
            missing = missing_scientific_evidence(request, response)
            if missing:
                blocked = {
                    "status": "BLOCKED",
                    "reason_code": BlockedMissingProviderEvidence.REASON_CODE,
                    "error_category": None,
                    "request_id": request_id,
                    "call_class": call.call_class,
                    "profile_id": self.profile.profile_id,
                    "missing_fields": list(missing),
                    "usage_source": response.usage_source,
                    "reason": (
                        "a scientific profile requires per-request provider "
                        "evidence; missing: " + ", ".join(missing)
                        + ". Absent usage is recorded as usage_source='absent' "
                          "with null counts and is NEVER written down as zero"),
                }
                self.blocked.append(blocked)
                raise BlockedMissingProviderEvidence(blocked)

        # Policy attestations are re-checked here, not merely copied: the
        # contract dataclass already refuses a non-zero retry / a true
        # fallback at construction, so a violation at this point would mean
        # the response did not come through that dataclass at all.
        if response.retry_count != 0 or response.fallback_used:
            raise ProviderContractViolation(
                "response claims a retry or a fallback; no such path exists in "
                "the scaffold and none can be enabled without a user-approved "
                "profile + DECISION node + superseding release")

        if self.usage_ledger is not None:
            self.usage_ledger.record(
                self.profile.profile_id,
                request_id=response.request_id,
                model_snapshot=response.model_snapshot,
                usage=UsageObservation.from_response(response))

        return ProviderGenResponse(
            text=response.text,
            tool_call=response.tool_call,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_s=response.latency_s,
            gpu_peak_alloc_gb=response.local_extensions.get("gpu_peak_alloc_gb"),
            rendered_prompt_sha256=request.metadata.rendered_prompt_sha256,
            finish_status=response.finish_status,
            request_id=response.request_id,
            provider=response.provider,
            model_snapshot=response.model_snapshot,
            provider_request_id=response.provider_request_id,
            call_class=call.call_class,
            request_payload_sha256=request_payload_sha256,
            messages_sha256=request.metadata.messages_sha256,
            n_messages=len(typed),
            usage_source=response.usage_source,
            usage_reported=response.usage_source in ("provider_reported",
                                                     "locally_computed"),
            parameter_observability=response.parameter_observability,
            effective_max_output_tokens=response.effective_max_output_tokens,
            effective_temperature=response.effective_temperature,
            effective_top_p=response.effective_top_p,
            parameter_mismatch=response.parameter_mismatch,
            finish_reason=response.finish_reason,
            cap_reached=response.cap_reached,
            error_category=response.error_category,
            # Literals, guarded above: the package-wide AST invariant requires
            # every `fallback_used=` in this package to be the constant False,
            # so that no expression can ever evaluate to True at runtime.
            retry_count=0,
            fallback_used=False,
            scientific_result_eligible=self.scientific_result_eligible)

    # -- evidence -----------------------------------------------------------
    def _transcript_entry(self, request: GenerationRequest,
                          response: GenerationResponse, call: ResolvedCall,
                          request_payload_sha256: str,
                          n_messages: int) -> dict:
        entry = {
            "request_id": request.request_id,
            "call_class": call.call_class,
            "provider": response.provider,
            "profile_id": self.profile.profile_id,
            "model_snapshot": response.model_snapshot,
            "provider_request_id": response.provider_request_id,
            "request_payload_sha256": request_payload_sha256,
            "rendered_prompt_sha256": request.metadata.rendered_prompt_sha256,
            "messages_sha256": request.metadata.messages_sha256,
            "n_messages": n_messages,
            # The 8b/9b marker: this shim forwards whatever list the caller
            # supplies. The current adapter supplies ONE message
            # (marble_adapter.py:383 + :329-331), so the fact is RECORDED here
            # rather than repaired — repairing it edits a hash-bound program.
            "upstream_single_message": n_messages == 1,
            "requested_max_output_tokens": request.requested_max_output_tokens,
            "requested_temperature": request.requested_temperature,
            "requested_top_p": request.requested_top_p,
            "effective_max_output_tokens": response.effective_max_output_tokens,
            "effective_temperature": response.effective_temperature,
            "effective_top_p": response.effective_top_p,
            "parameter_observability": response.parameter_observability,
            "parameter_mismatch": response.parameter_mismatch,
            "top_p_normalized": response.top_p_normalized,
            "top_p_normalization_basis": response.top_p_normalization_basis,
            "matrix_sha256": request.metadata.matrix_sha256,
            "stop_configuration_sha256": request.metadata.stop_configuration_sha256,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.total_tokens,
            "usage_source": response.usage_source,
            "usage_reported": response.usage_source in ("provider_reported",
                                                        "locally_computed"),
            "latency_s": response.latency_s,
            "finish_reason": response.finish_reason,
            "finish_status": response.finish_status,
            "cap_reached": response.cap_reached,
            "error_category": response.error_category,
            "error_detail_sha256": response.error_detail_sha256,
            "retry_count": response.retry_count,
            "fallback_used": response.fallback_used,
            "scientific_result_eligible": self.scientific_result_eligible,
            "n_tools_offered": len(request.tools or ()),
            "tool_choice": request.tool_choice,
        }
        assert_artifact_key_free(entry, context="provider transcript entry")
        return entry

    def manifest(self) -> dict[str, Any]:
        """Successor of ``generation_rpc.GenerationClient.manifest()``.

        Same artifact position and the same transcript-based gates; the
        local-runtime fields (torch/transformers/cuda) generalize to
        ``(provider, model_snapshot, endpoint_class)`` per contract Section 3.
        """
        rendered = {e["rendered_prompt_sha256"] for e in self.transcript}
        messages_hashes = {e["messages_sha256"] for e in self.transcript}
        absent_usage = sum(1 for e in self.transcript if not e["usage_reported"])
        manifest = {
            "schema": self.SCHEMA,
            "decision_basis": ["MODEL_PROVIDER_CONTRACT.md MD-F1..MD-F5",
                               "D-RUNTIME-SPLIT-01 (seam position unchanged)",
                               "D-GEN-PER-CALL-01 (matrix unedited)"],
            "provider": self.provider.provider_name,
            "profile_id": self.profile.profile_id,
            "model_snapshot_pinned": self.provider.expected_model_snapshot(),
            "endpoint_class": ("in_process_no_transport"
                               if self.provider.provider_name == "mock"
                               else "declared_by_profile"),
            "evidence_policy": self.evidence_policy,
            "scientific_result_eligible": self.scientific_result_eligible,
            "retry_policy": "none",
            "fallback_policy": "none",
            "secrets_in_payload": False,
            "hidden_states_in_payload": False,
            "logprobs_requested": False,
            "matrix_sha256": matrix_sha256(),
            "n_requests": len(self.transcript),
            "transport_invocations": self.provider.transport_invocations,
            "requests_with_absent_usage": absent_usage,
            "usage_totals_are_lower_bound": absent_usage > 0,
            "distinct_rendered_prompt_sha256": len(rendered),
            "distinct_messages_sha256": len(messages_hashes),
            "single_message_forwarding_requests": sum(
                1 for e in self.transcript if e["upstream_single_message"]),
            "known_unrepaired_defects": [
                {"id": "8b/9b single-message forwarding",
                 "site": "src/phase2/marble_adapter.py:383 + :329-331",
                 "status": "RECORDED_NOT_REPAIRED",
                 "reason": ("the file is bound transitively via "
                            "evidence_contract.py:89; repair is successor-"
                            "contract work, and this shim records the fact "
                            "instead of hiding it")},
            ],
            "transcript": list(self.transcript),
            "blocked": list(self.blocked),
            "usage_ledger_summary": (
                self.usage_ledger.summary(self.profile.profile_id)
                if self.usage_ledger is not None else None),
        }
        assert_artifact_key_free(manifest, context="provider gen-client manifest")
        return manifest


def seam_response_surface() -> tuple[str, ...]:
    """The attribute names the existing adapter reads off a generation result.

    Kept as data so a regression test can compare it against what
    ``marble_adapter.RealMarbleBinding._generate`` actually reads (AST) and
    against :class:`ProviderGenResponse`'s fields — the F-SMOKE-PATH-01 lesson:
    a seam that is only claimed to fit is not a seam that fits.
    """
    return ("text", "tool_call", "prompt_tokens", "completion_tokens",
            "latency_s", "gpu_peak_alloc_gb", "rendered_prompt_sha256")
