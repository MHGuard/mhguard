"""MockProvider — deterministic in-process test double (contract Section 3).

Successor of the scripted worker's ROLE (deterministic, no LLM, no network,
no subprocess), but NOT of its output shapes: the old ScriptedGenerator
hard-codes the superseded ``<EVIDENCE_SUMMARY>``+``<FINAL>`` actor contract
(scripts/phase2/generation_worker.py:115-121, audit row 16-scripted REFACTOR),
and a mock that rehearses a superseded contract is the F-SMOKE-PATH-01 class.
The default canned text here is deterministic plain text derived from the
request identity — it deliberately does NOT emit the old actor markers.

Records every request (``requests`` holds the full GenerationRequest
objects). Deterministic: the same request produces byte-identical text.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping

from .base import GenerationProvider, Transport
from .contract import GenerationRequest, GenerationResponse
from .profiles import ModelProfile

MOCK_MODEL_SNAPSHOT = "mock-deterministic-2026-08-14"


def _default_canned_text(payload: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(
        f"{payload['call_class']}:{payload['messages_sha256']}".encode()
    ).hexdigest()[:16]
    return (f"deterministic mock reply for call_class="
            f"{payload['call_class']} digest={digest}")


class _InProcessMockTransport:
    """Deterministic canned-response transport: dict in, dict out. No
    network, no subprocess, no model. Canned overrides are keyed by
    call_class or by request_id (request_id wins)."""

    def __init__(self, canned: Mapping[str, str] | None = None) -> None:
        self._canned = dict(canned or {})
        self.payloads: list[Mapping[str, Any]] = []

    def __call__(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.payloads.append(payload)
        text = self._canned.get(
            payload["request_id"],
            self._canned.get(payload["call_class"],
                             _default_canned_text(payload)))
        return {
            "request_id": payload["request_id"],
            "model_snapshot": MOCK_MODEL_SNAPSHOT,
            "text": text,
            "effective_max_output_tokens": payload["max_output_tokens"],
            "effective_temperature": payload["temperature"],
            "effective_top_p": payload["top_p"],
            "finish_reason": "mock_stop",
        }


class MockProvider(GenerationProvider):
    """Deterministic canned responses; records every request."""

    provider_name = "mock"

    def __init__(self, profile: ModelProfile,
                 canned: Mapping[str, str] | None = None,
                 transport: Transport | None = None) -> None:
        self.mock_transport = (_InProcessMockTransport(canned)
                               if transport is None else None)
        super().__init__(profile,
                         transport if transport is not None
                         else self.mock_transport)
        self.requests: list[GenerationRequest] = []

    def expected_model_snapshot(self) -> str:
        return MOCK_MODEL_SNAPSHOT

    def build_payload(self, request: GenerationRequest) -> dict:
        # Full message list, always — never messages[0] alone.
        return {
            "request_id": request.request_id,
            "call_class": request.call_class,
            "messages": [m.wire_dict() for m in request.messages],
            "messages_sha256": request.metadata.messages_sha256,
            "max_output_tokens": request.requested_max_output_tokens,
            "temperature": request.requested_temperature,
            "top_p": request.requested_top_p,
        }

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        return super().generate(request)

    def parse_result(self, request: GenerationRequest,
                     raw: Mapping[str, Any],
                     latency_s: float) -> GenerationResponse:
        return GenerationResponse(
            request_id=str(raw["request_id"]),
            provider="mock",
            model_snapshot=str(raw["model_snapshot"]),
            provider_request_id=None,
            text=str(raw["text"]),
            tool_call=None,
            effective_max_output_tokens=raw["effective_max_output_tokens"],
            effective_temperature=raw["effective_temperature"],
            effective_top_p=raw["effective_top_p"],
            parameter_observability="verified",
            top_p_normalized=False,
            top_p_normalization_basis=None,
            parameter_mismatch=(
                raw["effective_max_output_tokens"]
                != request.requested_max_output_tokens
                or raw["effective_temperature"]
                != request.requested_temperature
                or raw["effective_top_p"] != request.requested_top_p),
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            usage_source="absent",
            latency_s=latency_s,
            finish_reason=str(raw["finish_reason"]),
            cap_reached=False,
            finish_status="ok",
            error_category=None,
            error_detail_sha256=None,
            retry_count=0,
            fallback_used=False,
            local_extensions={},
        )
