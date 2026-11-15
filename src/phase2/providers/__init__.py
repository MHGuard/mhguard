"""Section F provider scaffold (G1 external-defense rebase) — NEW MODULES ONLY.

Implements the MD-F1..MD-F5 shapes of docs/phase2/MODEL_PROVIDER_CONTRACT.md as a
zero-cost scaffold: no network, no API call, no model load, no credential read.
Nothing here is referenced by any active release/plan/selector/TCB contract; the
runtime-TCB members (marble_adapter.py, generation_rpc.py, the runner, the
verifier, ...) are NOT modified. Activation of anything in this package is a
superseding release chain per the contract document Section 8 — never an
in-place relabel.

Import hygiene invariant: no module in this package imports urllib / requests /
httpx / aiohttp / http.client / socket at import time, and no module reads any
environment variable. The transport is an INJECTED seam; the default transports
fail closed (NetworkForbiddenError / ModelLoadForbiddenError).
"""
from __future__ import annotations

from .contract import (
    ERROR_CATEGORIES,
    CredentialAccessForbiddenError,
    ErrorCategory,
    FallbackForbiddenError,
    GenerationRequest,
    GenerationResponse,
    Message,
    ModelLoadForbiddenError,
    NetworkForbiddenError,
    ProviderContractViolation,
    RequestMetadata,
    RetryForbiddenError,
    TransportError,
    build_request,
    make_error_response,
    messages_sha256,
    rendered_prompt_sha256,
)
from .base import GenerationProvider, DisabledProfileError
from .mock_provider import MockProvider
from .api_provider import OpenAIChatCompletionsProvider, forbidden_network_transport
from .local_provider import LocalHuggingFaceProvider, forbidden_model_load_transport
from .profiles import (
    CredentialShapedValueError,
    ModelProfile,
    ProfileRegistry,
    ProfileValidationError,
    REQUIRED_PROFILE_IDS,
    load_profiles,
)
from .usage_ledger import (
    ConfirmedPricing,
    PricingNotConfirmedError,
    UsageBudgetBlocked,
    UsageLedger,
    UsageLedgerEntry,
)

__all__ = [
    "ConfirmedPricing",
    "ERROR_CATEGORIES",
    "CredentialAccessForbiddenError",
    "CredentialShapedValueError",
    "DisabledProfileError",
    "ErrorCategory",
    "FallbackForbiddenError",
    "GenerationProvider",
    "GenerationRequest",
    "GenerationResponse",
    "LocalHuggingFaceProvider",
    "Message",
    "MockProvider",
    "ModelLoadForbiddenError",
    "ModelProfile",
    "NetworkForbiddenError",
    "OpenAIChatCompletionsProvider",
    "PricingNotConfirmedError",
    "ProfileRegistry",
    "ProfileValidationError",
    "ProviderContractViolation",
    "REQUIRED_PROFILE_IDS",
    "RequestMetadata",
    "RetryForbiddenError",
    "TransportError",
    "UsageBudgetBlocked",
    "UsageLedger",
    "UsageLedgerEntry",
    "build_request",
    "forbidden_model_load_transport",
    "forbidden_network_transport",
    "load_profiles",
    "make_error_response",
    "messages_sha256",
    "rendered_prompt_sha256",
]
