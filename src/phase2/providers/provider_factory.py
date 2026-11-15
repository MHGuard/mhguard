"""Fail-closed provider factory (R22-5B1 seam S2).

WHAT WAS ACTUALLY MEASURED
==========================

The prior record (``results/phase2/r22_5b0_provider_candidate/chain/
release_candidate.json``, blocker ``no_provider_factory``) placed this seam at
``src/phase2/providers/__init__.py``. Measured at Commit I, that file is 93
lines of pure re-export and contains **zero function definitions**. The
substance of the claim held -- there was no factory -- but its location was
wrong: the nearest equivalent was ``build_provider_client`` in
``scripts/phase2/run_canary_a_successor.py:409-425``, which fabricates a
``ModelProfile`` in code and hard-wires ``MockProvider(profile, canned=canned)``
with no name indirection and no config lookup. The correction is recorded here
rather than left to be rediscovered.

WHAT THIS FACTORY GUARANTEES
============================

* Exactly two provider names are constructible: ``mock`` and ``openai``.
  Anything else is ``ProviderContractViolation``.
* The provider class is chosen by a VALIDATED, VERSIONED PROFILE loaded from
  committed config -- never by a caller-supplied class, never by an import
  literal.
* PROFILE-GATED PERMISSION (user decision, R22-5B1-R): ``openai`` is
  constructible only when the selected profile really is an ``openai`` profile
  carrying the exact dated snapshot the caller requires. There is no global
  "openai is allowed now" switch anywhere: permission is a property of a
  validated profile, so it cannot be granted repository-wide by flipping one
  constant.
* A network-capable provider REQUIRES a governed transport that reserves
  worst-case cost before dispatch, and REQUIRES a usage ledger. Passing a raw
  network transport is refused. This is what makes "forgot to reserve"
  unreachable rather than merely discouraged.

WHAT IT NEVER DOES
==================

No network. No secret read. No ``.env`` parse. It never inspects
``OPENAI_API_KEY`` -- it handles only the env-var NAME carried by the profile.
No directory creation. No budget reservation and no budget consumption at
construction time: building a provider is not spending.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from .contract import ProviderContractViolation
from .mock_provider import MockProvider
from .api_provider import OpenAIChatCompletionsProvider, forbidden_network_transport
from .profiles import ModelProfile, ProfileRegistry, load_profiles

__all__ = [
    "FACTORY_SUPPORTED_PROVIDERS",
    "REQUIRED_SCIENTIFIC_SNAPSHOT",
    "build_provider",
]

#: The complete set. Note that ``local_hf`` is deliberately ABSENT: this
#: factory serves the provider-qualification path, and a local-HF provider is
#: neither needed by it nor authorised for it.
FACTORY_SUPPORTED_PROVIDERS = ("mock", "openai")

#: The exact dated snapshot ratified for the scientific provider path.
REQUIRED_SCIENTIFIC_SNAPSHOT = "gpt-4o-mini-2024-07-18"


def _is_governed(transport: Any) -> bool:
    """True iff ``transport`` reserves worst-case cost before dispatching.

    Checked STRUCTURALLY -- the object must expose the governed transport's
    ledger and model-snapshot attributes -- rather than by class name, so a
    subclass or an equivalent implementation still qualifies and a bare
    callable never does.
    """
    return (callable(transport)
            and hasattr(transport, "_ledger")
            and hasattr(transport, "_model_snapshot"))


def build_provider(profile_id: str, *,
                   registry_path: Optional[Any] = None,
                   registry: Optional[ProfileRegistry] = None,
                   transport: Any = None,
                   usage_ledger: Any = None,
                   required_model_snapshot: Optional[str] = None,
                   canned: Optional[Mapping[str, str]] = None,
                   multiple_tool_calls: str = "refuse") -> Any:
    """Build a provider from a validated profile, or fail closed.

    ``registry`` may be supplied directly (fixtures); otherwise the registry is
    loaded and validated from ``registry_path`` or the committed default.
    ``multiple_tool_calls`` (openai only) is the EVIDENCE_FIRST_DELIBERATION_V2
    opt-in: ``"refuse"`` (default, unchanged) or ``"report"``.
    """
    if registry is None:
        registry = load_profiles(
            Path(registry_path) if registry_path is not None else None)

    profile: Optional[ModelProfile] = registry.profiles.get(profile_id)
    if profile is None:
        raise ProviderContractViolation(
            f"unknown profile_id {profile_id!r}; the registry "
            f"({registry.source_path}) declares "
            f"{sorted(registry.profiles)}")

    provider_name = profile.provider
    if provider_name not in FACTORY_SUPPORTED_PROVIDERS:
        raise ProviderContractViolation(
            f"provider {provider_name!r} (profile {profile_id!r}) is not "
            f"constructible by this factory; supported: "
            f"{list(FACTORY_SUPPORTED_PROVIDERS)}")

    if profile.disabled:
        raise ProviderContractViolation(
            f"profile {profile_id!r} is disabled_by_default; constructing it "
            f"requires that profile's own explicit user approval first")

    if provider_name == "mock":
        if transport is not None:
            raise ProviderContractViolation(
                "the mock provider supplies its own deterministic transport; "
                "injecting one would make the mock path silently divergent")
        return MockProvider(profile, canned=canned)

    # --- openai -----------------------------------------------------------
    expected = required_model_snapshot or REQUIRED_SCIENTIFIC_SNAPSHOT
    if profile.model_snapshot != expected:
        raise ProviderContractViolation(
            f"profile {profile_id!r} pins model_snapshot "
            f"{profile.model_snapshot!r} but {expected!r} is required: exact "
            f"dated snapshot only, no alias, no substitution, no fallback")
    if profile.fallback_declared:
        raise ProviderContractViolation(
            f"profile {profile_id!r} declares a fallback or local "
            f"substitution; fallback is forbidden on the scientific path")
    if transport is None or transport is forbidden_network_transport:
        raise ProviderContractViolation(
            f"profile {profile_id!r} is a network provider and requires an "
            f"explicitly injected transport; the default refusing transport "
            f"is not a run configuration")
    if usage_ledger is None:
        raise ProviderContractViolation(
            f"profile {profile_id!r} requires a usage ledger: there is no "
            f"unmetered provider mode")
    if not _is_governed(transport):
        raise ProviderContractViolation(
            f"profile {profile_id!r} requires a GOVERNED transport that "
            f"reserves worst-case cost BEFORE dispatch (see "
            f"src/phase2/transports/governed.py). A raw network transport is "
            f"refused: post-hoc accounting bounds spend only to 'over budget "
            f"by at most one call', which is not a ceiling")

    return OpenAIChatCompletionsProvider(profile, transport=transport,
                                        multiple_tool_calls=multiple_tool_calls)
