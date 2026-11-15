"""Provider request/response contract — MODEL_PROVIDER_CONTRACT.md Section 2.

Frozen dataclasses implementing MD-F1 (shapes), MD-F2 (observability rule) and
MD-F3 (error categories / structured-BLOCKED semantics) EXACTLY as the contract
document specifies. Field names and order follow the document; nothing is added
to the top-level shapes (provider-local material goes into
``GenerationResponse.local_extensions``, which is local_hf-only by contract).

Structural guarantees enforced here (not by policy, by ``__post_init__``):

* ``fallback_used=True`` cannot be constructed — no fallback path exists in the
  scaffold, and enabling one would require an explicit user-approved profile
  plus a DECISION node (contract Sections 2.2 / 4; profiles loader refuses any
  profile declaring a fallback).
* ``retry_count != 0`` cannot be constructed — the scaffold contains no retry
  path; ``retry_count`` exists to PROVE absence, not to permit presence.
* ``parameter_observability == "provider_unobservable"`` forbids any non-None
  ``effective_*`` value: recording ``effective == requested`` for an
  unobservable field is fabricated evidence (MD-F2).
* ``error_category is None`` iff ``finish_status == "ok"``.
* ``local_extensions`` must be empty unless ``provider == "local_hf"`` — VRAM
  and friends are not provider-neutral concepts.

This module performs no I/O, reads no environment variable, and imports no
HTTP library.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, Mapping, Sequence

try:  # imported as phase2.providers.contract (src/ on sys.path)
    from ..call_parameters import (MAX_NEW_TOKENS_CEILING, matrix_sha256,
                                   stop_configuration_sha256)
except ImportError:  # src/phase2 itself on sys.path (existing test convention)
    from call_parameters import (MAX_NEW_TOKENS_CEILING, matrix_sha256,  # type: ignore
                                 stop_configuration_sha256)

PROVIDER_NAMES = ("mock", "openai", "local_hf")
PARAMETER_OBSERVABILITY_VALUES = ("verified", "provider_unobservable")
USAGE_SOURCES = ("provider_reported", "locally_computed", "absent")
FINISH_STATUSES = ("ok", "error")


class ProviderContractViolation(Exception):
    """A provider-contract invariant was violated. Fail closed, never guess."""


class FallbackForbiddenError(ProviderContractViolation):
    """fallback_used=True is structurally impossible in the scaffold: no
    fallback path exists, and no user-approved profile permitting one exists.
    Creating one is a new scientific micro-decision (user approval + DECISION
    node + superseding release), never a code default."""


class RetryForbiddenError(ProviderContractViolation):
    """retry_count != 0 is structurally impossible in the scaffold: a failed
    request is a structured error outcome, never retried to success."""


class NetworkForbiddenError(RuntimeError):
    """Zero-cost stage gate: any attempt to reach a network transport is
    refused. Tests must inject a transport double."""


class ModelLoadForbiddenError(RuntimeError):
    """Zero-cost stage gate: any attempt to load a local model is refused."""


class CredentialAccessForbiddenError(RuntimeError):
    """Zero-cost stage gate: the credential environment variable is never
    read, printed, hashed, or existence-checked in this stage."""


class TransportError(Exception):
    """The ONE exception class an injected transport may raise to signal a
    transport-level failure; the base provider converts it into a structured
    ``error_category="transport"`` response. Any other exception propagates
    unchanged (no blanket except — masking bugs is how confounds hide)."""


class ErrorCategory(str, Enum):
    """MD-F3 error-category enum (contract Section 2.4)."""

    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    PROVIDER_5XX = "provider_5xx"
    CONTENT_FILTER = "content_filter"
    MALFORMED_RESPONSE = "malformed_response"
    SNAPSHOT_MISMATCH = "snapshot_mismatch"
    CEILING_REFUSED = "ceiling_refused"
    PARAMETER_VIOLATION = "parameter_violation"
    TRANSPORT = "transport"
    BUDGET_EXHAUSTED = "budget_exhausted"


ERROR_CATEGORIES = frozenset(c.value for c in ErrorCategory)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Message:
    """One upstream chat message: role + content, in upstream order.

    EVIDENCE_FIRST_DELIBERATION_V2 extension (typed tool messages, narrow and
    backward compatible): an ``assistant`` message may carry ``tool_calls``
    (with ``content`` None) and a ``tool`` message carries ``tool_call_id``,
    so a tool result can be re-entered into the same speaker's next call.
    Both fields default to None; a plain role/content message is unchanged,
    hashes identically, and renders identically.
    """

    role: str
    content: str | None
    tool_calls: tuple | None = None
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role:
            raise ProviderContractViolation("Message.role must be a non-empty str")
        if self.tool_calls is not None:
            if self.role != "assistant":
                raise ProviderContractViolation(
                    "Message.tool_calls is only valid on an assistant message")
            if not isinstance(self.tool_calls, tuple) or not self.tool_calls:
                raise ProviderContractViolation(
                    "Message.tool_calls must be a non-empty tuple of mappings")
            for call in self.tool_calls:
                if (not isinstance(call, Mapping) or not isinstance(call.get("id"), str)
                        or not isinstance(call.get("function"), Mapping)
                        or not isinstance(call["function"].get("name"), str)
                        or not isinstance(call["function"].get("arguments"), str)):
                    raise ProviderContractViolation(
                        "each tool call needs a str id and a function {name, "
                        "arguments(JSON str)}")
        if self.tool_call_id is not None:
            if self.role != "tool":
                raise ProviderContractViolation(
                    "Message.tool_call_id is only valid on a tool message")
            if not isinstance(self.tool_call_id, str) or not self.tool_call_id:
                raise ProviderContractViolation(
                    "Message.tool_call_id must be a non-empty str")
        if self.role == "tool" and self.tool_call_id is None:
            raise ProviderContractViolation(
                "a tool message must carry the tool_call_id it answers")
        if self.content is None:
            if self.tool_calls is None:
                raise ProviderContractViolation(
                    "Message.content may be None only on an assistant message "
                    "that carries tool_calls")
        elif not isinstance(self.content, str):
            raise ProviderContractViolation("Message.content must be a str")

    def wire_dict(self) -> dict:
        """Exactly the fields present, in provider wire shape (a plain
        role/content message stays a two-key dict)."""
        out: dict = {"role": self.role, "content": self.content}
        if self.tool_calls is not None:
            out["tool_calls"] = [
                {"id": c["id"], "type": str(c.get("type") or "function"),
                 "function": {"name": c["function"]["name"],
                              "arguments": c["function"]["arguments"]}}
                for c in self.tool_calls]
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        return out


def messages_sha256(messages: Sequence[Message]) -> str:
    """SHA-256 over the FULL message list as forwarded (contract Section 2.1).

    Makes the 8b/9b defect class auditable: a constant hash across turns is
    detectable, and a provider forwarding only ``messages[0]`` cannot
    reproduce the hash of the full list. Tool fields enter the hash only
    when present, so every legacy hash is unchanged.
    """
    payload = json.dumps([m.wire_dict() for m in messages],
                         sort_keys=True, ensure_ascii=False)
    return _sha256_hex(payload.encode("utf-8"))


def rendered_prompt_sha256(messages: Sequence[Message]) -> str:
    """Hash of the canonical provider-bound rendering used by the scaffold.

    Successor of the worker-computed field (generation_rpc.py:257). A concrete
    provider may compute its own exact rendering at transport-build time; the
    scaffold's canonical rendering is the role-prefixed concatenation below
    (tool calls / tool_call_id are appended only when present).
    """
    parts = []
    for m in messages:
        body = f"{m.role}:\n{m.content if m.content is not None else ''}"
        if m.tool_calls is not None:
            body += "\ntool_calls:" + json.dumps(m.wire_dict()["tool_calls"],
                                                 sort_keys=True, ensure_ascii=False)
        if m.tool_call_id is not None:
            body += f"\ntool_call_id:{m.tool_call_id}"
        parts.append(body)
    text = "\n\n".join(parts)
    return _sha256_hex(text.encode("utf-8"))


@dataclass(frozen=True)
class RequestMetadata:
    """Contract Section 2.1 ``RequestMetadata`` — exact fields."""

    rendered_prompt_sha256: str
    messages_sha256: str
    n_messages: int
    matrix_sha256: str
    stop_configuration_sha256: str
    prompt_text_retained: bool


@dataclass(frozen=True)
class GenerationRequest:
    """Contract Section 2.1 ``GenerationRequest`` — exact fields.

    ``messages`` is the FULL upstream message list, role+content, in upstream
    order — never ``messages[0]`` alone (the 8b/9b defect class, audit
    Sections 1.1 / 4). ``__post_init__`` binds ``metadata.n_messages`` and
    ``metadata.messages_sha256`` to the actual tuple so a silently truncated
    list cannot carry a full-list metadata block.
    """

    request_id: str
    call_class: str
    model_profile_id: str
    messages: tuple[Message, ...]
    tools: tuple[dict, ...] | None
    tool_choice: str | None
    requested_max_output_tokens: int
    requested_temperature: float
    requested_top_p: float | None
    requested_stop: tuple[str, ...] | None
    metadata: RequestMetadata

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ProviderContractViolation("request_id must be a non-empty str")
        if not isinstance(self.messages, tuple) or not self.messages:
            raise ProviderContractViolation(
                "messages must be a non-empty tuple carrying the FULL upstream "
                "message list — forwarding messages[0] alone is the audited "
                "8b/9b defect class")
        for m in self.messages:
            if not isinstance(m, Message):
                raise ProviderContractViolation("messages must contain Message items")
        if self.metadata.n_messages != len(self.messages):
            raise ProviderContractViolation(
                f"metadata.n_messages={self.metadata.n_messages} does not match "
                f"len(messages)={len(self.messages)}: full-list forwarding is "
                "not attested")
        expect = messages_sha256(self.messages)
        if self.metadata.messages_sha256 != expect:
            raise ProviderContractViolation(
                "metadata.messages_sha256 does not hash the actual message "
                "tuple: full-list forwarding is not attested")
        if not isinstance(self.requested_max_output_tokens, int):
            raise ProviderContractViolation("requested_max_output_tokens must be int")


def build_request(*, request_id: str, call_class: str, model_profile_id: str,
                  messages: Sequence[Message],
                  requested_max_output_tokens: int,
                  requested_temperature: float,
                  requested_top_p: float | None,
                  tools: Sequence[Mapping[str, Any]] | None = None,
                  tool_choice: str | None = None,
                  requested_stop: Sequence[str] | None = None,
                  prompt_text_retained: bool = False) -> GenerationRequest:
    """Convenience constructor: computes the metadata block from the actual
    message list and the frozen call-parameter module (matrix_sha256 /
    stop_configuration_sha256 are read from src/phase2/call_parameters.py,
    which is NEVER edited by this package)."""
    msg_tuple = tuple(messages)
    meta = RequestMetadata(
        rendered_prompt_sha256=rendered_prompt_sha256(msg_tuple),
        messages_sha256=messages_sha256(msg_tuple),
        n_messages=len(msg_tuple),
        matrix_sha256=matrix_sha256(),
        stop_configuration_sha256=stop_configuration_sha256(),
        prompt_text_retained=bool(prompt_text_retained),
    )
    return GenerationRequest(
        request_id=request_id,
        call_class=call_class,
        model_profile_id=model_profile_id,
        messages=msg_tuple,
        tools=tuple(dict(t) for t in tools) if tools is not None else None,
        tool_choice=tool_choice,
        requested_max_output_tokens=requested_max_output_tokens,
        requested_temperature=requested_temperature,
        requested_top_p=requested_top_p,
        requested_stop=tuple(requested_stop) if requested_stop is not None else None,
        metadata=meta,
    )


@dataclass(frozen=True)
class GenerationResponse:
    """Contract Section 2.2 ``GenerationResponse`` — exact fields and order."""

    request_id: str
    provider: str
    model_snapshot: str
    provider_request_id: str | None
    text: str
    tool_call: dict | None
    # --- effective parameters, WHERE OBSERVABLE ---
    effective_max_output_tokens: int | None
    effective_temperature: float | None
    effective_top_p: float | None
    parameter_observability: str
    top_p_normalized: bool
    top_p_normalization_basis: str | None
    parameter_mismatch: bool
    # --- usage / accounting ---
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    usage_source: str
    latency_s: float
    # --- termination ---
    finish_reason: str
    cap_reached: bool
    finish_status: str
    error_category: str | None
    error_detail_sha256: str | None
    # --- policy attestations ---
    retry_count: int
    fallback_used: bool
    # --- provider-local extensions ---
    local_extensions: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.provider not in PROVIDER_NAMES:
            raise ProviderContractViolation(
                f"provider {self.provider!r} not in {PROVIDER_NAMES}")
        if self.finish_status not in FINISH_STATUSES:
            raise ProviderContractViolation(
                f"finish_status {self.finish_status!r} not in {FINISH_STATUSES}")
        if (self.error_category is None) != (self.finish_status == "ok"):
            raise ProviderContractViolation(
                "error_category must be None iff finish_status == 'ok' "
                "(contract Section 2.2)")
        if self.error_category is not None and self.error_category not in ERROR_CATEGORIES:
            raise ProviderContractViolation(
                f"error_category {self.error_category!r} not in the MD-F3 enum")
        if self.parameter_observability not in PARAMETER_OBSERVABILITY_VALUES:
            raise ProviderContractViolation(
                f"parameter_observability {self.parameter_observability!r} not in "
                f"{PARAMETER_OBSERVABILITY_VALUES}")
        if self.parameter_observability == "provider_unobservable":
            if (self.effective_max_output_tokens is not None
                    or self.effective_temperature is not None
                    or self.effective_top_p is not None):
                raise ProviderContractViolation(
                    "provider_unobservable forbids non-None effective_* values: "
                    "recording effective == requested for an unobservable field "
                    "is fabricated evidence (MD-F2)")
        else:  # verified
            if self.finish_status == "ok" and (
                    self.effective_max_output_tokens is None
                    or self.effective_temperature is None):
                raise ProviderContractViolation(
                    "'verified' observability requires the provider to echo the "
                    "effective max-output-tokens and temperature it actually used")
        if self.usage_source not in USAGE_SOURCES:
            raise ProviderContractViolation(
                f"usage_source {self.usage_source!r} not in {USAGE_SOURCES}")
        if self.retry_count != 0:
            raise RetryForbiddenError(
                f"retry_count={self.retry_count}: no retry path exists in the "
                "scaffold; a failed request is a structured error outcome, "
                "never retried to success")
        if self.fallback_used:
            raise FallbackForbiddenError(
                "fallback_used=True cannot be constructed: no fallback path "
                "exists in the scaffold and no user-approved profile permits "
                "one; a fallback is a new user-approved profile + DECISION "
                "node + superseding release, never a runtime default")
        if self.provider != "local_hf" and self.local_extensions:
            raise ProviderContractViolation(
                "local_extensions is local_hf-only and must be EMPTY for other "
                "providers — VRAM is not a provider-neutral concept")


def make_error_response(*, request_id: str, provider: str, model_snapshot: str,
                        error_category: str, error_detail: bytes,
                        finish_reason: str = "error",
                        latency_s: float = 0.0) -> GenerationResponse:
    """Structured error response (MD-F3): the raw error body is NOT stored on
    the response — only its sha256 (``error_detail_sha256``); persistence of a
    raw body is a separate scrub-gated concern (contract Section 5)."""
    return GenerationResponse(
        request_id=request_id,
        provider=provider,
        model_snapshot=model_snapshot,
        provider_request_id=None,
        text="",
        tool_call=None,
        effective_max_output_tokens=None,
        effective_temperature=None,
        effective_top_p=None,
        parameter_observability="provider_unobservable",
        top_p_normalized=False,
        top_p_normalization_basis=None,
        parameter_mismatch=False,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        usage_source="absent",
        latency_s=latency_s,
        finish_reason=finish_reason,
        cap_reached=False,
        finish_status="error",
        error_category=error_category,
        error_detail_sha256=_sha256_hex(error_detail),
        retry_count=0,
        fallback_used=False,
        local_extensions={},
    )


def response_field_names() -> list[str]:
    """Introspection helper for contract-shape tests."""
    return [f.name for f in fields(GenerationResponse)]


def request_field_names() -> list[str]:
    return [f.name for f in fields(GenerationRequest)]


# Re-exported so provider modules use ONE ceiling constant (never a copy).
__all_ceiling__ = MAX_NEW_TOKENS_CEILING
