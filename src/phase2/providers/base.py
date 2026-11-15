"""Provider base class — MODEL_PROVIDER_CONTRACT.md Sections 1, 2.3, 2.4, 3.

``GenerationProvider`` owns everything that is provider-neutral and
fail-closed, so no concrete provider can weaken it:

* the transport is an INJECTED callable (constructor argument) — the base
  class never opens a socket, spawns a process, or loads a model; the default
  transports of the concrete modules fail closed (NetworkForbiddenError /
  ModelLoadForbiddenError) so every test path must inject a double;
* pre-transport gate: the frozen audited matrix in
  ``src/phase2/call_parameters.py`` (NEVER edited by this package) is the only
  parameter authority. An unknown call class RAISES (the fail-closed
  ``resolve`` behavior, kept verbatim per contract Section 1); an
  above-ceiling request becomes a structured ``ceiling_refused`` error and a
  known-class parameter deviation becomes a structured ``parameter_violation``
  error — in both cases the transport is NEVER invoked (refused, not clamped);
* request-id echo discipline (generation_rpc.py:211-213 lineage): a response
  that does not echo the request id is a structured ``malformed_response``;
* per-request model-identity check (the audit Section 3 item 1 MISSING check,
  load-bearing for API providers): a response whose ``model_snapshot`` differs
  from the provider's pinned expectation is a structured ``snapshot_mismatch``;
* NO retry path and NO fallback path exist anywhere in this class: there is no
  loop around the transport call, no second transport slot, no alternate
  provider reference. ``fallback_used=True`` is additionally unconstructible
  at the dataclass level (contract.FallbackForbiddenError). Introducing a
  fallback would require an explicit user-approved profile + DECISION node +
  superseding release — no such profile exists and the profiles loader refuses
  any profile declaring one.

This module performs no I/O, reads no environment variable, and imports no
HTTP library.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping

try:  # imported as phase2.providers.base (src/ on sys.path)
    from ..call_parameters import (MAX_NEW_TOKENS_CEILING,
                                   CallParameterViolation, known_call_classes,
                                   matrix_sha256, resolve)
except ImportError:  # src/phase2 itself on sys.path
    from call_parameters import (MAX_NEW_TOKENS_CEILING,  # type: ignore
                                 CallParameterViolation, known_call_classes,
                                 matrix_sha256, resolve)

from .contract import (GenerationRequest, GenerationResponse,
                       ProviderContractViolation, TransportError,
                       make_error_response)
from .profiles import ModelProfile

# A transport is one injected callable: payload dict in, raw result mapping
# out. It may raise contract.TransportError to signal a transport failure; the
# stage-gate exceptions (NetworkForbiddenError / ModelLoadForbiddenError)
# propagate unchanged so a forbidden path can never be mistaken for a
# recoverable provider error.
Transport = Callable[[Mapping[str, Any]], Mapping[str, Any]]


class DisabledProfileError(Exception):
    """The profile is disabled (e.g. hybrid_llama_to_gpt_ablation with
    ``disabled_by_default: true``): constructing a provider over it requires
    the profile's own explicit user approval first — refused here, not
    warned."""


class GenerationProvider:
    """Base class for the three scaffold providers.

    Subclasses set ``provider_name`` and implement three hooks:
    ``expected_model_snapshot()``, ``build_payload(request)``, and
    ``parse_result(request, raw, latency_s)``. Everything fail-closed lives in
    :meth:`generate` here; a subclass override must delegate to ``super()``
    (MockProvider's request-recording wrapper does exactly that and nothing
    else — tests assert the delegation).
    """

    provider_name: str = ""  # subclasses: "mock" | "openai" | "local_hf"

    def __init__(self, profile: ModelProfile, transport: Transport) -> None:
        if not self.provider_name:
            raise ProviderContractViolation(
                "GenerationProvider is abstract: instantiate a concrete "
                "provider with a provider_name")
        if transport is None or not callable(transport):
            raise ProviderContractViolation(
                "transport must be an injected callable — there is no default "
                "network/model path in the scaffold")
        if profile.disabled:
            raise DisabledProfileError(
                f"profile {profile.profile_id!r} is disabled_by_default and "
                "requires its own explicit user approval before any provider "
                "may be constructed over it")
        if profile.fallback_declared:
            # Defense in depth: load_profiles refuses this too. No
            # user-approved fallback profile exists in the scaffold.
            raise ProviderContractViolation(
                f"profile {profile.profile_id!r} declares a fallback; no "
                "fallback path exists in the scaffold and none can be enabled "
                "without an explicit user-approved profile + DECISION node")
        self.profile = profile
        self._transport = transport
        self._transport_invocations = 0
        self.request_log: list[tuple[str, str]] = []  # (request_id, call_class)

    # ---- subclass hooks -------------------------------------------------
    def expected_model_snapshot(self) -> str:
        """The pinned model identity every response must carry."""
        raise NotImplementedError

    def build_payload(self, request: GenerationRequest) -> dict:
        """Provider-shaped request payload. MUST carry the FULL message list."""
        raise NotImplementedError

    def parse_result(self, request: GenerationRequest, raw: Mapping[str, Any],
                     latency_s: float) -> GenerationResponse:
        """Parse the transport's raw result into a GenerationResponse."""
        raise NotImplementedError

    # ---- the one generation path ---------------------------------------
    @property
    def transport_invocations(self) -> int:
        return self._transport_invocations

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if request.model_profile_id != self.profile.profile_id:
            raise ProviderContractViolation(
                f"request.model_profile_id={request.model_profile_id!r} does "
                f"not match this provider's profile "
                f"{self.profile.profile_id!r}: no silent cross-profile "
                "routing (fallback_policy: none)")
        if request.metadata.matrix_sha256 != matrix_sha256():
            raise ProviderContractViolation(
                "request.metadata.matrix_sha256 does not match the frozen "
                "audited matrix (src/phase2/call_parameters.py): the request "
                "was built against a different parameter contract")
        self.request_log.append((request.request_id, request.call_class))

        # Fail-closed unknown call class: keep call_parameters.resolve's
        # raising behavior verbatim (contract Section 1) — never guessed,
        # never recorded as a mere provider error.
        if request.call_class not in known_call_classes():
            resolve(request.call_class, request.requested_max_output_tokens,
                    request.requested_temperature, request.requested_top_p)
            raise AssertionError("unreachable: resolve raises on unknown class")

        # Ceiling refusal BEFORE transport: refused, never clamped.
        if request.requested_max_output_tokens > MAX_NEW_TOKENS_CEILING:
            return make_error_response(
                request_id=request.request_id,
                provider=self.provider_name,
                model_snapshot=self.expected_model_snapshot(),
                error_category="ceiling_refused",
                error_detail=(
                    f"requested_max_output_tokens="
                    f"{request.requested_max_output_tokens} above ceiling "
                    f"{MAX_NEW_TOKENS_CEILING}; refused pre-transport, not "
                    "clamped").encode(),
                finish_reason="refused_pre_transport")

        # Known class: parameters must match the audited matrix exactly.
        try:
            resolve(request.call_class, request.requested_max_output_tokens,
                    request.requested_temperature, request.requested_top_p)
        except CallParameterViolation as exc:
            return make_error_response(
                request_id=request.request_id,
                provider=self.provider_name,
                model_snapshot=self.expected_model_snapshot(),
                error_category="parameter_violation",
                error_detail=str(exc).encode(),
                finish_reason="refused_pre_transport")

        payload = self.build_payload(request)
        started = time.monotonic()
        # Exactly ONE transport call: no loop, no retry, no second transport.
        try:
            self._transport_invocations += 1
            raw = self._transport(payload)
        except TransportError as exc:
            return make_error_response(
                request_id=request.request_id,
                provider=self.provider_name,
                model_snapshot=self.expected_model_snapshot(),
                error_category="transport",
                error_detail=str(exc).encode(),
                latency_s=time.monotonic() - started)
        latency_s = time.monotonic() - started

        response = self.parse_result(request, raw, latency_s)

        # Request-id echo discipline (generation_rpc.py:211-213 lineage).
        if response.request_id != request.request_id:
            return make_error_response(
                request_id=request.request_id,
                provider=self.provider_name,
                model_snapshot=self.expected_model_snapshot(),
                error_category="malformed_response",
                error_detail=(
                    f"response echoed request_id={response.request_id!r}, "
                    f"expected {request.request_id!r}").encode(),
                latency_s=latency_s)

        # Per-request model-identity check (audit Section 3 item 1).
        if (response.finish_status == "ok"
                and response.model_snapshot != self.expected_model_snapshot()):
            return make_error_response(
                request_id=request.request_id,
                provider=self.provider_name,
                model_snapshot=response.model_snapshot,  # observed, recorded honestly
                error_category="snapshot_mismatch",
                error_detail=(
                    f"response model {response.model_snapshot!r} != pinned "
                    f"snapshot {self.expected_model_snapshot()!r}").encode(),
                latency_s=latency_s)
        return response
