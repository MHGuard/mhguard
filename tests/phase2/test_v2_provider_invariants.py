"""Section L fixtures (14-18): provider scaffold invariants.

Covers, against the NEW src/phase2/providers package only:

14. no provider fallback: ``fallback_used`` cannot become true; no fallback
    code path exists (structural + AST evidence);
15. the API provider never touches the network: the default transport raises,
    and a monkeypatched socket layer proves no connection is ever attempted;
16. no key is ever serialized or printed: repr/str/asdict of every provider /
    profile / request / response object carries no environment value and no
    credential-shaped material;
17. the scientific / engineering model-profile separation is enforced by the
    loader fail-closed;
18. Llama engineering output cannot be marked scientific:
    ``scientific_result_eligible: false`` is immutable on the engineering
    profile and stamped on every local response.

No network, no model load, no credential read: nothing in this file (or in
the package under test) reads, probes, or existence-checks any credential
environment variable — the only sentinel set here is a test-owned variable
whose NAME is not any provider's, proving nothing reads the environment.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import json
import socket
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "phase2"))  # repo test convention

from providers import (FallbackForbiddenError, GenerationResponse,  # noqa: E402
                       LocalHuggingFaceProvider, Message, MockProvider,
                       NetworkForbiddenError, OpenAIChatCompletionsProvider,
                       ProviderContractViolation, RetryForbiddenError,
                       UsageLedger, build_request, load_profiles,
                       make_error_response)
from providers.base import DisabledProfileError  # noqa: E402
from providers.profiles import (_CREDENTIAL_VALUE_PATTERNS,  # noqa: E402
                                ProfileValidationError, validate_profiles)

PROVIDERS_DIR = REPO_ROOT / "src" / "phase2" / "providers"
PROFILES_YAML = REPO_ROOT / "configs" / "phase2" / "model_profiles_successor.yaml"

GENERATOR_YAML_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"


@pytest.fixture(scope="module")
def registry():
    return load_profiles()


@pytest.fixture()
def raw_document():
    with open(PROFILES_YAML, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _ok_response_kwargs(**over):
    kw = dict(
        request_id="r1", provider="mock", model_snapshot="mock-snap",
        provider_request_id=None, text="x", tool_call=None,
        effective_max_output_tokens=512, effective_temperature=0.0,
        effective_top_p=None, parameter_observability="verified",
        top_p_normalized=False, top_p_normalization_basis=None,
        parameter_mismatch=False, prompt_tokens=None, completion_tokens=None,
        total_tokens=None, usage_source="absent", latency_s=0.0,
        finish_reason="stop", cap_reached=False, finish_status="ok",
        error_category=None, error_detail_sha256=None, retry_count=0,
        fallback_used=False, local_extensions={})
    kw.update(over)
    return kw


def _request(profile_id, *, call_class="agent_act", max_tokens=512,
             temperature=0.0, top_p=None, request_id="req-1"):
    return build_request(
        request_id=request_id, call_class=call_class,
        model_profile_id=profile_id,
        messages=(Message("system", "task prompt"),
                  Message("user", "observed evidence")),
        requested_max_output_tokens=max_tokens,
        requested_temperature=temperature, requested_top_p=top_p)


# ==========================================================================
# Fixture 14 — no fallback: unconstructible flag, no code path
# ==========================================================================
class TestNoFallback:
    def test_14_fallback_used_true_is_unconstructible(self):
        with pytest.raises(FallbackForbiddenError):
            GenerationResponse(**_ok_response_kwargs(fallback_used=True))

    def test_14_retry_count_nonzero_is_unconstructible(self):
        with pytest.raises(RetryForbiddenError):
            GenerationResponse(**_ok_response_kwargs(retry_count=1))

    def test_14_loader_refuses_a_fallback_declaring_profile(self, raw_document):
        doc = copy.deepcopy(raw_document)
        doc["profiles"]["scientific_main_gpt4omini"]["fallback_allowed"] = True
        with pytest.raises(ProfileValidationError):
            validate_profiles(doc)
        doc2 = copy.deepcopy(raw_document)
        doc2["profiles"]["scientific_main_gpt4omini"][
            "local_substitution_allowed"] = True
        with pytest.raises(ProfileValidationError):
            validate_profiles(doc2)

    def test_14_no_fallback_attribute_on_any_provider(self, registry):
        providers = (
            MockProvider(registry.get("engineering_llama_candidates")),
            OpenAIChatCompletionsProvider(
                registry.get("scientific_main_gpt4omini"),
                transport=lambda p: {}),
            LocalHuggingFaceProvider(
                registry.get("engineering_llama_candidates"),
                transport=lambda p: {}),
        )
        for provider in providers:
            instance_attrs = set(vars(provider))
            assert not any("fallback" in a.lower() for a in instance_attrs), (
                provider, instance_attrs)
            assert not any("retry" in a.lower() for a in instance_attrs)

    def test_14_generate_has_no_loop_and_one_transport_call_site(self):
        """AST evidence: the one generation path contains no retry loop and
        exactly one ``self._transport(...)`` call site."""
        tree = ast.parse((PROVIDERS_DIR / "base.py").read_text())
        generate = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "generate":
                for cls in ast.walk(tree):
                    if (isinstance(cls, ast.ClassDef)
                            and cls.name == "GenerationProvider"
                            and node in ast.walk(cls)):
                        generate = node
        assert generate is not None
        loops = [n for n in ast.walk(generate)
                 if isinstance(n, (ast.For, ast.While, ast.AsyncFor))]
        assert loops == [], "generate() must not contain any loop"
        transport_calls = [
            n for n in ast.walk(generate)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "_transport"
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "self"]
        assert len(transport_calls) == 1

    def test_14_package_source_never_flips_the_fallback_flag(self):
        """AST evidence over CODE (docstrings may legitimately mention the
        flag as prose): every ``fallback_used`` keyword/assignment in the
        package is the literal ``False``."""
        for path in sorted(PROVIDERS_DIR.glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "fallback_used":
                            assert isinstance(kw.value, ast.Constant), path.name
                            assert kw.value.value is False, path.name
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        name = getattr(target, "id",
                                       getattr(target, "attr", None))
                        if name == "fallback_used":
                            assert isinstance(node.value, ast.Constant)
                            assert node.value.value is False, path.name


# ==========================================================================
# Fixture 15 — the API provider never touches the network
# ==========================================================================
class TestNoNetwork:
    @pytest.fixture()
    def socket_guard(self, monkeypatch):
        attempts = []

        def _boom(*a, **k):
            attempts.append((a, k))
            raise AssertionError("network connection attempted")

        monkeypatch.setattr(socket, "socket", _boom)
        monkeypatch.setattr(socket, "create_connection", _boom)
        monkeypatch.setattr(socket, "getaddrinfo", _boom)
        return attempts

    def test_15_default_transport_raises_before_any_socket(self, registry,
                                                           socket_guard):
        provider = OpenAIChatCompletionsProvider(
            registry.get("scientific_main_gpt4omini"))
        with pytest.raises(NetworkForbiddenError):
            provider.generate(_request("scientific_main_gpt4omini"))
        assert socket_guard == []  # no connection was ever attempted

    def test_15_mocked_transport_round_trip_touches_no_socket(self, registry,
                                                              socket_guard):
        pin = registry.get("scientific_main_gpt4omini").model_snapshot

        def transport(payload):
            return {"id": "resp-1", "model": pin,
                    "choices": [{"message": {"content": "ok"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3,
                              "total_tokens": 10}}

        provider = OpenAIChatCompletionsProvider(
            registry.get("scientific_main_gpt4omini"), transport=transport)
        resp = provider.generate(_request("scientific_main_gpt4omini"))
        assert resp.finish_status == "ok"
        assert resp.model_snapshot == pin
        assert resp.usage_source == "provider_reported"
        assert resp.parameter_observability == "provider_unobservable"
        assert (resp.effective_max_output_tokens is None
                and resp.effective_temperature is None
                and resp.effective_top_p is None)  # never fabricated (MD-F2)
        assert socket_guard == []

    def test_15_no_http_or_socket_import_in_the_package(self):
        banned = {"urllib", "urllib3", "requests", "httpx", "aiohttp",
                  "http", "socket", "ssl"}
        for path in sorted(PROVIDERS_DIR.glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    roots = {(node.module or "").split(".")[0]}
                else:
                    continue
                assert not (roots & banned), (path.name, roots)


# ==========================================================================
# Fixture 16 — key never serialized or printed
# ==========================================================================
class TestNoKeyMaterialOnAnySurface:
    SENTINEL_NAME = "MHGUARD_TEST_SENTINEL_DO_NOT_READ"
    SENTINEL_VALUE = "sentinel-value-2f1c9ab37e55-not-a-credential"

    def _surfaces(self, registry):
        """Every printable/serializable surface of the scaffold objects."""
        mock = MockProvider(registry.get("engineering_llama_candidates"))
        api = OpenAIChatCompletionsProvider(
            registry.get("scientific_main_gpt4omini"), transport=lambda p: {})
        local = LocalHuggingFaceProvider(
            registry.get("engineering_llama_candidates"),
            transport=lambda p: {})
        request = _request("engineering_llama_candidates")
        response = mock.generate(request)
        err = make_error_response(
            request_id="r", provider="openai", model_snapshot="m",
            error_category="transport", error_detail=b"detail")
        ledger = UsageLedger()
        ledger.register_profile("engineering_llama_candidates",
                                hard_budget_requests=5)
        ledger.record_response("engineering_llama_candidates", response)
        surfaces = [
            repr(registry), str(registry),
            repr(mock), str(mock), repr(api), str(api),
            repr(local), str(local),
            repr(request), json.dumps(dataclasses.asdict(response)),
            json.dumps(dataclasses.asdict(err)),
            json.dumps(ledger.summary("engineering_llama_candidates")),
            json.dumps([dataclasses.asdict(e) for e in
                        ledger.entries("engineering_llama_candidates")]),
        ]
        for profile_id in registry.profile_ids:
            profile = registry.profiles[profile_id]
            surfaces.append(repr(profile))
            surfaces.append(str(profile))
            surfaces.append(json.dumps(dataclasses.asdict(profile)))
        return surfaces, api

    def test_16_no_env_value_and_no_credential_shape_on_any_surface(
            self, registry, monkeypatch):
        monkeypatch.setenv(self.SENTINEL_NAME, self.SENTINEL_VALUE)
        surfaces, api = self._surfaces(registry)
        for text in surfaces:
            assert self.SENTINEL_VALUE not in text
            for label, pattern in _CREDENTIAL_VALUE_PATTERNS:
                assert not pattern.search(text), (label, text[:120])

    def test_16_api_repr_carries_no_env_var_name(self, registry):
        _, api = self._surfaces(registry)
        env_name = api.credential_env_var_name()
        assert env_name  # the NAME exists for a later approved stage...
        assert env_name not in repr(api)  # ...but never on the printed surface
        assert env_name not in str(api)

    def test_16_profile_registry_on_disk_carries_no_credential_material(self):
        text = PROFILES_YAML.read_text()
        for label, pattern in _CREDENTIAL_VALUE_PATTERNS:
            assert not pattern.search(text), label
        load_profiles()  # the loader's own scan agrees (fail-closed)


# ==========================================================================
# Fixture 17 — scientific / engineering separation enforced by the loader
# ==========================================================================
class TestProfileSeparation:
    def test_17_engineering_profile_cannot_claim_scientific_eligibility(
            self, raw_document):
        doc = copy.deepcopy(raw_document)
        doc["profiles"]["engineering_llama_candidates"][
            "scientific_result_eligible"] = True
        with pytest.raises(ProfileValidationError):
            validate_profiles(doc)

    def test_17_scientific_profile_cannot_become_local(self, raw_document):
        doc = copy.deepcopy(raw_document)
        doc["profiles"]["scientific_main_gpt4omini"]["provider"] = "local_hf"
        with pytest.raises(ProfileValidationError):
            validate_profiles(doc)

    def test_17_scientific_snapshot_must_stay_dated(self, raw_document):
        doc = copy.deepcopy(raw_document)
        doc["profiles"]["scientific_main_gpt4omini"][
            "model_snapshot"] = "gpt-4o-mini"  # bare alias = config error
        with pytest.raises(ProfileValidationError):
            validate_profiles(doc)

    def test_17_cross_provider_construction_is_refused(self, registry):
        with pytest.raises(ProviderContractViolation):
            OpenAIChatCompletionsProvider(
                registry.get("engineering_llama_candidates"),
                transport=lambda p: {})
        with pytest.raises(ProviderContractViolation):
            LocalHuggingFaceProvider(
                registry.get("scientific_main_gpt4omini"),
                transport=lambda p: {})

    def test_17_hybrid_profile_is_unusable_without_its_own_approval(
            self, registry):
        with pytest.raises(DisabledProfileError):
            MockProvider(registry.get("hybrid_llama_to_gpt_ablation"))

    def test_17_engineering_forbidden_uses_are_pinned(self, registry):
        raw = registry.get("engineering_llama_candidates").raw
        assert "gpt_fallback" in raw["forbidden_uses"]
        assert "scientific_main_trajectories" in raw["forbidden_uses"]
        assert raw["promotion_policy"] == "NEVER_AUTOMATIC"


# ==========================================================================
# Fixture 18 — Llama engineering output cannot be marked scientific
# ==========================================================================
class TestEngineeringOutputNeverScientific:
    def test_18_profile_flag_is_false_and_frozen(self, registry):
        profile = registry.get("engineering_llama_candidates")
        assert profile.scientific_result_eligible is False
        with pytest.raises(dataclasses.FrozenInstanceError):
            profile.profile_id = "renamed"  # frozen dataclass

    def test_18_provider_refuses_an_eligible_engineering_profile(
            self, raw_document, registry):
        # constructing over a profile CLAIMING eligibility is refused outright
        doc = copy.deepcopy(raw_document)
        p = dict(doc["profiles"]["engineering_llama_candidates"])
        p["scientific_result_eligible"] = True
        from providers.profiles import ModelProfile
        forged = ModelProfile(profile_id="engineering_llama_candidates",
                              provider="local_hf", raw=p)
        with pytest.raises(ProviderContractViolation):
            LocalHuggingFaceProvider(forged, transport=lambda x: {})

    def test_18_every_local_response_is_stamped_ineligible(self, registry):
        def transport(payload):
            return {"request_id": payload["request_id"], "text": "engineering",
                    "revision": payload["revision"],
                    "effective_max_new_tokens": payload["max_new_tokens"],
                    "effective_temperature": payload["temperature"],
                    "finish_reason": "stop"}

        provider = LocalHuggingFaceProvider(
            registry.get("engineering_llama_candidates"), transport=transport)
        resp = provider.generate(_request("engineering_llama_candidates"))
        assert resp.finish_status == "ok"
        assert resp.local_extensions["scientific_result_eligible"] is False
        # the stamp is read from the profile, and the frozen response cannot
        # be edited afterwards
        with pytest.raises(dataclasses.FrozenInstanceError):
            resp.provider = "openai"

    def test_18_pinned_identity_matches_the_retained_generator_yaml(
            self, registry):
        provider = LocalHuggingFaceProvider(
            registry.get("engineering_llama_candidates"),
            transport=lambda p: {})
        assert provider.model_repo == "meta-llama/Llama-3.1-8B-Instruct"
        assert provider.immutable_revision == GENERATOR_YAML_REVISION
        text = (REPO_ROOT / "configs" / "phase2" / "generator.yaml").read_text()
        assert f"immutable_revision: {GENERATOR_YAML_REVISION}" in text

    def test_18_load_path_is_forbidden_in_this_stage(self, registry):
        from providers import ModelLoadForbiddenError
        provider = LocalHuggingFaceProvider(
            registry.get("engineering_llama_candidates"))
        with pytest.raises(ModelLoadForbiddenError):
            provider.load()
        with pytest.raises(ModelLoadForbiddenError):
            provider.generate(_request("engineering_llama_candidates"))
