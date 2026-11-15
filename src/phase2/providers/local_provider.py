"""LocalHuggingFaceProvider stub (contract Section 3, D5 role).

Maps the ``engineering_llama_candidates`` profile onto the EXISTING pinned
Llama identity (``model_repo`` + 40-hex ``immutable_revision``, mirroring the
retained ``configs/phase2/generator.yaml`` pins). Zero-cost stage:

* the load path (:meth:`LocalHuggingFaceProvider.load`) RAISES
  ``ModelLoadForbiddenError`` — no torch import, no weight file touched, no
  CUDA context;
* the default transport (:func:`forbidden_model_load_transport`) also raises,
  so generation without an injected double is impossible;
* every response carries ``scientific_result_eligible: False`` inside
  ``local_extensions``, read from the engineering profile — local-HF output
  is engineering evidence only, never Main-eligible, and NEVER a GPT
  fallback (the profiles loader enforces both at load time).

``local_extensions`` is the local_hf-only field of the contract (Section 2.2):
VRAM and friends are not provider-neutral concepts and appear only here.
"""
from __future__ import annotations

from typing import Any, Mapping, NoReturn

from .base import GenerationProvider, Transport
from .contract import (GenerationRequest, GenerationResponse,
                       ModelLoadForbiddenError, ProviderContractViolation)
from .profiles import ModelProfile


def forbidden_model_load_transport(payload: Mapping[str, Any]) -> NoReturn:
    """Default transport: the zero-cost stage forbids any model load."""
    raise ModelLoadForbiddenError(
        "local model load/generation is forbidden in this stage: no weights "
        "are opened, no CUDA context is created. Tests must inject a "
        "transport double; live local generation stays behind the existing "
        "governed runtime (D-RUNTIME-SPLIT-01), not this scaffold")


class LocalHuggingFaceProvider(GenerationProvider):
    """Stub adapter over the pinned local Llama identity (engineering only)."""

    provider_name = "local_hf"

    def __init__(self, profile: ModelProfile,
                 transport: Transport = forbidden_model_load_transport) -> None:
        if profile.provider != "local_hf":
            raise ProviderContractViolation(
                f"profile {profile.profile_id!r} has provider "
                f"{profile.provider!r}; LocalHuggingFaceProvider requires a "
                "'local_hf' profile — no cross-provider substitution")
        if not profile.model_repo or not profile.immutable_revision:
            raise ProviderContractViolation(
                f"profile {profile.profile_id!r} must pin model_repo and "
                "immutable_revision (the retained generator.yaml identity)")
        if profile.scientific_result_eligible:
            raise ProviderContractViolation(
                "a local_hf profile must carry scientific_result_eligible: "
                "false (D5) — refusing to construct")
        super().__init__(profile, transport)

    # ---- identity -------------------------------------------------------
    @property
    def model_repo(self) -> str:
        return str(self.profile.model_repo)

    @property
    def immutable_revision(self) -> str:
        return str(self.profile.immutable_revision)

    def expected_model_snapshot(self) -> str:
        # For local_hf the snapshot IS the pinned immutable revision
        # (contract Section 2.2: "for local_hf, the pinned revision").
        return self.immutable_revision

    # ---- forbidden load path -------------------------------------------
    def load(self) -> NoReturn:
        """Loading the model is forbidden in this stage — always raises."""
        raise ModelLoadForbiddenError(
            f"refusing to load {self.model_repo}@{self.immutable_revision}: "
            "no model load is permitted in the zero-cost scaffold stage")

    # ---- hooks ----------------------------------------------------------
    def build_payload(self, request: GenerationRequest) -> dict:
        # Full message list, always — never messages[0] alone (8b/9b class).
        return {
            "request_id": request.request_id,
            "call_class": request.call_class,
            "messages": [{"role": m.role, "content": m.content}
                         for m in request.messages],
            "messages_sha256": request.metadata.messages_sha256,
            "model_repo": self.model_repo,
            "revision": self.immutable_revision,
            "max_new_tokens": request.requested_max_output_tokens,
            "temperature": request.requested_temperature,
            "top_p": request.requested_top_p,
        }

    def parse_result(self, request: GenerationRequest,
                     raw: Mapping[str, Any],
                     latency_s: float) -> GenerationResponse:
        completion_tokens = raw.get("completion_tokens")
        prompt_tokens = raw.get("prompt_tokens")
        usage_known = (prompt_tokens is not None
                       and completion_tokens is not None)
        extensions: dict[str, Any] = {
            # Read from the engineering profile — never hard-coded True
            # anywhere; engineering output is never Main-eligible (D5).
            "scientific_result_eligible":
                self.profile.scientific_result_eligible,
            "model_repo": self.model_repo,
            "immutable_revision": self.immutable_revision,
        }
        if raw.get("gpu_peak_alloc_gb") is not None:
            extensions["gpu_peak_alloc_gb"] = raw["gpu_peak_alloc_gb"]
        if raw.get("dtype") is not None:
            extensions["dtype"] = raw["dtype"]
        return GenerationResponse(
            request_id=str(raw["request_id"]),
            provider="local_hf",
            model_snapshot=str(raw.get("revision",
                                       self.immutable_revision)),
            provider_request_id=None,
            text=str(raw["text"]),
            tool_call=(dict(raw["tool_call"]) if raw.get("tool_call")
                       else None),
            effective_max_output_tokens=raw.get("effective_max_new_tokens"),
            effective_temperature=raw.get("effective_temperature"),
            effective_top_p=raw.get("effective_top_p"),
            parameter_observability="verified",
            top_p_normalized=bool(raw.get("top_p_normalized", False)),
            top_p_normalization_basis=raw.get("top_p_normalization_basis"),
            parameter_mismatch=(
                raw.get("effective_max_new_tokens")
                != request.requested_max_output_tokens
                or raw.get("effective_temperature")
                != request.requested_temperature),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=((prompt_tokens + completion_tokens)
                          if usage_known else None),
            usage_source=("locally_computed" if usage_known else "absent"),
            latency_s=latency_s,
            finish_reason=str(raw.get("finish_reason", "unknown")),
            # Basis: local tensor arithmetic (generation_worker.py:243-244
            # lineage) — reported by the transport double here, never
            # inferred silently by the provider.
            cap_reached=bool(raw.get("cap_reached", False)),
            finish_status="ok",
            error_category=None,
            error_detail_sha256=None,
            retry_count=0,
            fallback_used=False,
            local_extensions=extensions,
        )
