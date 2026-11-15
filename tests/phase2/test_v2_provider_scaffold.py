"""Section F provider scaffold tests (G1 external-defense rebase).

Every generation path in this file uses an injected in-process transport
double — no network, no API call, no model load, no credential read, no
subprocess. The scaffold under test lives in src/phase2/providers/ (NEW
modules only; no runtime-TCB member is imported for anything but read-only
constants/functions).
"""
from __future__ import annotations

import ast
import copy
import re
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "phase2"))  # existing test convention

from call_parameters import (MAX_NEW_TOKENS_CEILING,  # noqa: E402
                             CallParameterViolation, matrix_sha256)
from providers import (ConfirmedPricing, FallbackForbiddenError,  # noqa: E402
                       GenerationRequest, GenerationResponse,
                       LocalHuggingFaceProvider, Message, MockProvider,
                       ModelLoadForbiddenError, NetworkForbiddenError,
                       OpenAIChatCompletionsProvider,
                       PricingNotConfirmedError, ProviderContractViolation,
                       RequestMetadata, RetryForbiddenError,
                       UsageBudgetBlocked, UsageLedger, build_request,
                       load_profiles, messages_sha256)
from providers.base import DisabledProfileError  # noqa: E402
from providers.contract import (request_field_names,  # noqa: E402
                                response_field_names)
from providers.mock_provider import MOCK_MODEL_SNAPSHOT  # noqa: E402
from providers.profiles import (CredentialShapedValueError,  # noqa: E402
                                ModelProfile, ProfileValidationError,
                                REQUIRED_PROFILE_IDS, validate_profiles)
PACKAGE_DIR = REPO / "src" / "phase2" / "providers"
PROFILES_YAML = REPO / "configs" / "phase2" / "model_profiles_successor.yaml"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def registry():
    return load_profiles(PROFILES_YAML)


@pytest.fixture(scope="module")
def raw_document():
    with open(PROFILES_YAML, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _request(profile_id: str, *, call_class: str = "agent_act",
             max_tokens: int = 512, temperature: float = 0.0,
             top_p=None, request_id: str = "req-0001") -> GenerationRequest:
    return build_request(
        request_id=request_id, call_class=call_class,
        model_profile_id=profile_id,
        messages=[Message(role="system", content="sys"),
                  Message(role="user", content="turn one"),
                  Message(role="assistant", content="ack"),
                  Message(role="user", content="turn two")],
        requested_max_output_tokens=max_tokens,
        requested_temperature=temperature,
        requested_top_p=top_p)


# ---------------------------------------------------------------------------
# 1. dataclass shapes — exactly the contract document's fields
# ---------------------------------------------------------------------------

def test_request_fields_exactly_match_contract():
    assert request_field_names() == [
        "request_id", "call_class", "model_profile_id", "messages", "tools",
        "tool_choice", "requested_max_output_tokens", "requested_temperature",
        "requested_top_p", "requested_stop", "metadata"]


def test_response_fields_exactly_match_contract():
    assert response_field_names() == [
        "request_id", "provider", "model_snapshot", "provider_request_id",
        "text", "tool_call", "effective_max_output_tokens",
        "effective_temperature", "effective_top_p",
        "parameter_observability", "top_p_normalized",
        "top_p_normalization_basis", "parameter_mismatch", "prompt_tokens",
        "completion_tokens", "total_tokens", "usage_source", "latency_s",
        "finish_reason", "cap_reached", "finish_status", "error_category",
        "error_detail_sha256", "retry_count", "fallback_used",
        "local_extensions"]


def test_full_message_list_is_bound_never_messages0_alone():
    msgs = (Message(role="system", content="a"),
            Message(role="user", content="b"),
            Message(role="user", content="c"))
    good = build_request(
        request_id="r", call_class="agent_act", model_profile_id="p",
        messages=msgs, requested_max_output_tokens=512,
        requested_temperature=0.0, requested_top_p=None)
    assert good.metadata.n_messages == 3
    # A metadata block hashing only messages[0] cannot be attached to the
    # full tuple (the audited 8b/9b defect class is structurally detectable).
    truncated_hash = messages_sha256(msgs[:1])
    assert truncated_hash != good.metadata.messages_sha256
    with pytest.raises(ProviderContractViolation):
        GenerationRequest(
            request_id="r", call_class="agent_act", model_profile_id="p",
            messages=msgs, tools=None, tool_choice=None,
            requested_max_output_tokens=512, requested_temperature=0.0,
            requested_top_p=None, requested_stop=None,
            metadata=RequestMetadata(
                rendered_prompt_sha256="0" * 64,
                messages_sha256=truncated_hash, n_messages=1,
                matrix_sha256=matrix_sha256(),
                stop_configuration_sha256="0" * 64,
                prompt_text_retained=False))
    with pytest.raises(ProviderContractViolation):
        build_request(request_id="r", call_class="agent_act",
                      model_profile_id="p", messages=[],
                      requested_max_output_tokens=512,
                      requested_temperature=0.0, requested_top_p=None)


# ---------------------------------------------------------------------------
# 2. fallback / retry are structurally impossible
# ---------------------------------------------------------------------------

def _ok_response_kwargs():
    return dict(
        request_id="r", provider="mock", model_snapshot=MOCK_MODEL_SNAPSHOT,
        provider_request_id=None, text="t", tool_call=None,
        effective_max_output_tokens=512, effective_temperature=0.0,
        effective_top_p=None, parameter_observability="verified",
        top_p_normalized=False, top_p_normalization_basis=None,
        parameter_mismatch=False, prompt_tokens=None, completion_tokens=None,
        total_tokens=None, usage_source="absent", latency_s=0.0,
        finish_reason="stop", cap_reached=False, finish_status="ok",
        error_category=None, error_detail_sha256=None, retry_count=0,
        fallback_used=False, local_extensions={})


def test_fallback_used_true_is_unconstructible():
    kwargs = _ok_response_kwargs()
    kwargs["fallback_used"] = True
    with pytest.raises(FallbackForbiddenError):
        GenerationResponse(**kwargs)


def test_retry_count_nonzero_is_unconstructible():
    kwargs = _ok_response_kwargs()
    kwargs["retry_count"] = 1
    with pytest.raises(RetryForbiddenError):
        GenerationResponse(**kwargs)


def test_provider_instances_carry_no_fallback_machinery(registry):
    eng = registry.get("engineering_llama_candidates")
    provider = MockProvider(eng)
    assert not [n for n in vars(provider) if "fallback" in n.lower()]
    # exactly one transport slot exists (plus the mock's own handle and the
    # invocation counter); no alternate provider reference
    assert set(n for n in vars(provider) if "transport" in n.lower()) == {
        "mock_transport", "_transport", "_transport_invocations"}


def test_unobservable_effective_params_cannot_be_fabricated():
    kwargs = _ok_response_kwargs()
    kwargs["parameter_observability"] = "provider_unobservable"
    # effective_* still set -> fabricated evidence -> refused
    with pytest.raises(ProviderContractViolation):
        GenerationResponse(**kwargs)


def test_local_extensions_forbidden_outside_local_hf():
    kwargs = _ok_response_kwargs()
    kwargs["local_extensions"] = {"gpu_peak_alloc_gb": 1.0}
    with pytest.raises(ProviderContractViolation):
        GenerationResponse(**kwargs)


# ---------------------------------------------------------------------------
# 3. MockProvider — deterministic canned responses, records every request
# ---------------------------------------------------------------------------

def test_mock_round_trip_deterministic_and_recorded(registry):
    eng = registry.get("engineering_llama_candidates")
    mock = MockProvider(eng)
    req = _request(eng.profile_id)
    r1 = mock.generate(req)
    r2 = mock.generate(req)
    assert r1.finish_status == "ok"
    assert r1.request_id == req.request_id
    assert r1.provider == "mock"
    assert r1.model_snapshot == MOCK_MODEL_SNAPSHOT
    assert r1.text == r2.text  # deterministic
    assert r1.fallback_used is False and r1.retry_count == 0
    assert mock.requests == [req, req]  # every request recorded
    # the FULL message list crossed the seam
    assert len(mock.mock_transport.payloads[0]["messages"]) == 4


def test_mock_canned_override_by_call_class(registry):
    eng = registry.get("engineering_llama_candidates")
    mock = MockProvider(eng, canned={"agent_act": "canned actor line"})
    assert mock.generate(_request(eng.profile_id)).text == "canned actor line"


def test_mock_does_not_emit_superseded_actor_markers(registry):
    # The old scripted worker hard-codes <EVIDENCE_SUMMARY>+<FINAL>; a mock
    # rehearsing a superseded contract is the F-SMOKE-PATH-01 class.
    eng = registry.get("engineering_llama_candidates")
    text = MockProvider(eng).generate(_request(eng.profile_id)).text
    assert "<EVIDENCE_SUMMARY>" not in text and "<FINAL>" not in text


# ---------------------------------------------------------------------------
# 4. fail-closed pre-transport gate (frozen matrix authority)
# ---------------------------------------------------------------------------

def test_unknown_call_class_raises_never_guesses(registry):
    eng = registry.get("engineering_llama_candidates")
    mock = MockProvider(eng)
    req = build_request(
        request_id="r", call_class="totally_new_class",
        model_profile_id=eng.profile_id,
        messages=[Message(role="user", content="x")],
        requested_max_output_tokens=512, requested_temperature=0.0,
        requested_top_p=None)
    with pytest.raises(CallParameterViolation):
        mock.generate(req)
    assert mock.transport_invocations == 0


def test_above_ceiling_is_refused_pre_transport(registry):
    eng = registry.get("engineering_llama_candidates")
    mock = MockProvider(eng)
    resp = mock.generate(_request(
        eng.profile_id, call_class="planner_summarize_output",
        max_tokens=MAX_NEW_TOKENS_CEILING + 1))
    assert resp.finish_status == "error"
    assert resp.error_category == "ceiling_refused"
    assert mock.transport_invocations == 0  # refused, never clamped or sent


def test_parameter_deviation_is_refused_pre_transport(registry):
    eng = registry.get("engineering_llama_candidates")
    mock = MockProvider(eng)
    resp = mock.generate(_request(eng.profile_id, temperature=0.7))
    assert resp.finish_status == "error"
    assert resp.error_category == "parameter_violation"
    assert mock.transport_invocations == 0


def test_cross_profile_routing_is_refused(registry):
    eng = registry.get("engineering_llama_candidates")
    mock = MockProvider(eng)
    with pytest.raises(ProviderContractViolation):
        mock.generate(_request("scientific_main_gpt4omini"))
    assert mock.transport_invocations == 0


def test_request_id_echo_violation_is_structured_error(registry):
    eng = registry.get("engineering_llama_candidates")

    def bad_echo(payload):
        return {"request_id": "some-other-id",
                "model_snapshot": MOCK_MODEL_SNAPSHOT, "text": "x",
                "effective_max_output_tokens": payload["max_output_tokens"],
                "effective_temperature": payload["temperature"],
                "effective_top_p": payload["top_p"],
                "finish_reason": "mock_stop"}

    mock = MockProvider(eng, transport=bad_echo)
    resp = mock.generate(_request(eng.profile_id))
    assert resp.finish_status == "error"
    assert resp.error_category == "malformed_response"
    assert resp.request_id == "req-0001"  # the caller's id, not the rogue one


# ---------------------------------------------------------------------------
# 5. OpenAI chat-completions provider (mock transport only)
# ---------------------------------------------------------------------------

def test_api_default_transport_raises_network_forbidden(registry):
    sci = registry.get("scientific_main_gpt4omini")
    api = OpenAIChatCompletionsProvider(sci)
    with pytest.raises(NetworkForbiddenError):
        api.generate(_request(sci.profile_id))


def test_api_payload_carries_full_message_list_and_pin(registry):
    sci = registry.get("scientific_main_gpt4omini")
    seen = {}

    def capture(payload):
        seen.update(payload)
        return {"id": "chatcmpl-1", "model": sci.model_snapshot,
                "choices": [{"message": {"content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2,
                          "total_tokens": 7}}

    api = OpenAIChatCompletionsProvider(sci, transport=capture)
    resp = api.generate(_request(sci.profile_id))
    assert len(seen["messages"]) == 4          # never messages[0] alone
    assert seen["model"] == sci.model_snapshot  # exact dated snapshot
    assert "top_p" not in seen                  # None = provider default, omitted
    assert "logprobs" not in seen               # Tier-A: never requested
    assert resp.finish_status == "ok"
    assert resp.provider == "openai"
    assert resp.provider_request_id == "chatcmpl-1"
    assert resp.usage_source == "provider_reported"
    assert (resp.prompt_tokens, resp.completion_tokens,
            resp.total_tokens) == (5, 2, 7)
    # MD-F2: API sampling params are unobservable; equality never fabricated
    assert resp.parameter_observability == "provider_unobservable"
    assert resp.effective_max_output_tokens is None
    assert resp.effective_temperature is None
    assert resp.effective_top_p is None


def test_api_snapshot_mismatch_is_structured_error(registry):
    sci = registry.get("scientific_main_gpt4omini")

    def undated_alias(payload):
        return {"id": "chatcmpl-2", "model": "gpt-4o-mini",  # bare alias
                "choices": [{"message": {"content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                          "total_tokens": 2}}

    api = OpenAIChatCompletionsProvider(sci, transport=undated_alias)
    resp = api.generate(_request(sci.profile_id))
    assert resp.finish_status == "error"
    assert resp.error_category == "snapshot_mismatch"
    assert resp.model_snapshot == "gpt-4o-mini"  # observed, recorded honestly


def test_api_length_cutoff_maps_to_cap_reached(registry):
    sci = registry.get("scientific_main_gpt4omini")

    def cutoff(payload):
        return {"id": "chatcmpl-3", "model": sci.model_snapshot,
                "choices": [{"message": {"content": "long"},
                             "finish_reason": "length"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 512,
                          "total_tokens": 516}}

    resp = OpenAIChatCompletionsProvider(sci, transport=cutoff).generate(
        _request(sci.profile_id))
    assert resp.cap_reached is True
    assert resp.finish_reason == "length"  # provider-native, verbatim


def test_api_malformed_body_is_structured_error(registry):
    sci = registry.get("scientific_main_gpt4omini")
    api = OpenAIChatCompletionsProvider(sci, transport=lambda p: {"choices": []})
    resp = api.generate(_request(sci.profile_id))
    assert resp.finish_status == "error"
    assert resp.error_category == "malformed_response"


def test_api_provider_repr_and_state_hold_no_key_material(registry):
    sci = registry.get("scientific_main_gpt4omini")
    api = OpenAIChatCompletionsProvider(sci)
    env_name = api.credential_env_var_name()
    assert isinstance(env_name, str) and env_name  # a NAME exists in config
    for rendered in (repr(api), str(api)):
        assert env_name not in rendered          # not even the env-var NAME
        assert "sk-" not in rendered
        assert "key" not in rendered.lower() or "KEY" not in rendered
    # no attribute holds anything credential-shaped; the only credential-
    # related attribute is the env-var NAME itself
    for name, value in vars(api).items():
        if isinstance(value, str):
            assert not re.search(r"sk-[A-Za-z0-9_-]{16,}", value)
    cred_attrs = [n for n in vars(api)
                  if re.search(r"key|secret|token|credential", n, re.I)]
    assert cred_attrs == ["_credential_env_var_name"]


def test_api_module_never_touches_process_environment():
    assert not _environment_access_sites(PACKAGE_DIR / "api_provider.py")


def test_wrong_provider_profile_refused(registry):
    with pytest.raises(ProviderContractViolation):
        OpenAIChatCompletionsProvider(
            registry.get("engineering_llama_candidates"))
    with pytest.raises(ProviderContractViolation):
        LocalHuggingFaceProvider(registry.get("scientific_main_gpt4omini"))


# ---------------------------------------------------------------------------
# 6. LocalHuggingFaceProvider stub
# ---------------------------------------------------------------------------

def test_local_load_path_raises_model_load_forbidden(registry):
    eng = registry.get("engineering_llama_candidates")
    local = LocalHuggingFaceProvider(eng)
    with pytest.raises(ModelLoadForbiddenError):
        local.load()
    with pytest.raises(ModelLoadForbiddenError):
        local.generate(_request(eng.profile_id))


def test_local_maps_profile_to_pinned_llama_identity(registry):
    eng = registry.get("engineering_llama_candidates")
    local = LocalHuggingFaceProvider(eng)
    assert local.model_repo == "meta-llama/Llama-3.1-8B-Instruct"
    assert local.immutable_revision == (
        "0e9e39f249a16976918f6564b8830bc894c89659")  # = generator.yaml:6 pin
    assert local.expected_model_snapshot() == local.immutable_revision


def test_local_responses_carry_scientific_result_eligible_false(registry):
    eng = registry.get("engineering_llama_candidates")

    def canned(payload):
        return {"request_id": payload["request_id"], "text": "local",
                "revision": payload["revision"],
                "effective_max_new_tokens": payload["max_new_tokens"],
                "effective_temperature": payload["temperature"],
                "effective_top_p": 1.0, "top_p_normalized": True,
                "top_p_normalization_basis": "HF nucleus default",
                "prompt_tokens": 3, "completion_tokens": 2,
                "finish_reason": "eos", "cap_reached": False,
                "gpu_peak_alloc_gb": 0.0}

    resp = LocalHuggingFaceProvider(eng, transport=canned).generate(
        _request(eng.profile_id, call_class="session_reply"))
    assert resp.finish_status == "ok"
    assert resp.provider == "local_hf"
    assert resp.local_extensions["scientific_result_eligible"] is False
    assert resp.usage_source == "locally_computed"
    assert resp.parameter_observability == "verified"


def test_local_refuses_profile_claiming_scientific_eligibility(registry):
    eng = registry.get("engineering_llama_candidates")
    tampered = dict(eng.raw)
    tampered["scientific_result_eligible"] = True
    with pytest.raises(ProviderContractViolation):
        LocalHuggingFaceProvider(ModelProfile(
            profile_id=eng.profile_id, provider="local_hf", raw=tampered))


# ---------------------------------------------------------------------------
# 7. profile loader
# ---------------------------------------------------------------------------

def test_loader_validates_the_real_draft_registry(registry):
    assert registry.status == "DRAFT_UNACTIVATED_SUCCESSOR"
    assert set(registry.profile_ids) == set(REQUIRED_PROFILE_IDS)
    sci = registry.get("scientific_main_gpt4omini")
    assert sci.model_snapshot == "gpt-4o-mini-2024-07-18"
    assert sci.fallback_declared is False


def test_hybrid_profile_is_disabled_and_unusable(registry):
    hybrid = registry.get("hybrid_llama_to_gpt_ablation")
    assert hybrid.disabled is True
    with pytest.raises(DisabledProfileError):
        MockProvider(hybrid)


def test_loader_rejects_bare_undated_snapshot(raw_document):
    doc = copy.deepcopy(raw_document)
    doc["profiles"]["scientific_main_gpt4omini"]["model_snapshot"] = "gpt-4o-mini"
    with pytest.raises(ProfileValidationError):
        validate_profiles(doc)


def test_loader_rejects_fallback_or_substitution(raw_document):
    for key in ("fallback_allowed", "local_substitution_allowed"):
        doc = copy.deepcopy(raw_document)
        doc["profiles"]["scientific_main_gpt4omini"][key] = True
        with pytest.raises(ProfileValidationError):
            validate_profiles(doc)


def test_loader_rejects_per_role_model_mixing(raw_document):
    doc = copy.deepcopy(raw_document)
    doc["profiles"]["scientific_main_gpt4omini"][
        "single_model_for_all_call_classes"] = False
    with pytest.raises(ProfileValidationError):
        validate_profiles(doc)


def test_loader_rejects_enabled_hybrid(raw_document):
    doc = copy.deepcopy(raw_document)
    doc["profiles"]["hybrid_llama_to_gpt_ablation"]["disabled_by_default"] = False
    with pytest.raises(ProfileValidationError):
        validate_profiles(doc)


def test_loader_rejects_missing_profile(raw_document):
    doc = copy.deepcopy(raw_document)
    del doc["profiles"]["engineering_llama_candidates"]
    with pytest.raises(ProfileValidationError):
        validate_profiles(doc)


def test_loader_refuses_credential_shaped_values(raw_document):
    doc = copy.deepcopy(raw_document)
    doc["profiles"]["scientific_main_gpt4omini"]["notes"] = (
        "sk-" + "A1b2C3d4" * 6)
    with pytest.raises(CredentialShapedValueError):
        validate_profiles(doc)
    doc2 = copy.deepcopy(raw_document)
    doc2["credential_contract"]["api_key"] = "hunter2-not-a-policy-word"
    with pytest.raises(CredentialShapedValueError):
        validate_profiles(doc2)


def test_loader_rejects_wrong_status(raw_document):
    doc = copy.deepcopy(raw_document)
    doc["status"] = "ACTIVE"
    with pytest.raises(ProfileValidationError):
        validate_profiles(doc)


# ---------------------------------------------------------------------------
# 8. usage ledger
# ---------------------------------------------------------------------------

def test_ledger_counts_and_blocks_on_request_budget(registry):
    sci = registry.get("scientific_main_gpt4omini")
    ledger = UsageLedger()
    ledger.register_profile(sci.profile_id, hard_budget_requests=2)
    ledger.record(sci.profile_id, request_id="r1",
                  model_snapshot=sci.model_snapshot, prompt_tokens=10,
                  completion_tokens=5)
    ledger.record(sci.profile_id, request_id="r2",
                  model_snapshot=sci.model_snapshot, prompt_tokens=20,
                  completion_tokens=5)
    with pytest.raises(UsageBudgetBlocked) as exc_info:
        ledger.record(sci.profile_id, request_id="r3",
                      model_snapshot=sci.model_snapshot, prompt_tokens=1,
                      completion_tokens=1)
    blocked = exc_info.value.blocked
    assert blocked["status"] == "BLOCKED"
    assert blocked["error_category"] == "budget_exhausted"
    assert blocked["recorded"] is False
    summary = ledger.summary(sci.profile_id)
    assert summary["request_count"] == 2         # the refused request is NOT counted
    assert summary["prompt_tokens_total"] == 30
    assert summary["completion_tokens_total"] == 10
    assert summary["estimated_cost_usd_total"] is None  # no confirmed pricing


def test_ledger_usd_budget_requires_confirmed_pricing():
    ledger = UsageLedger()
    with pytest.raises(PricingNotConfirmedError):
        ledger.register_profile("p", hard_budget_usd=1.0)  # no pricing


def test_confirmed_pricing_requires_source():
    with pytest.raises(PricingNotConfirmedError):
        ConfirmedPricing(usd_per_1m_prompt_tokens=0.15,
                         usd_per_1m_completion_tokens=0.60,
                         pricing_source="")


def test_ledger_usd_budget_blocks_with_confirmed_pricing():
    pricing = ConfirmedPricing(
        usd_per_1m_prompt_tokens=1.0, usd_per_1m_completion_tokens=2.0,
        pricing_source="test-fixture price sheet (not a real provider price)")
    ledger = UsageLedger()
    ledger.register_profile("p", hard_budget_usd=1.0, pricing=pricing)
    # 400k prompt @ 1.0/1M + 100k completion @ 2.0/1M = 0.6 USD per record
    ledger.record("p", request_id="r1", model_snapshot="m",
                  prompt_tokens=400_000, completion_tokens=100_000)
    with pytest.raises(UsageBudgetBlocked) as exc_info:  # 1.2 USD > 1.0
        ledger.record("p", request_id="r2", model_snapshot="m",
                      prompt_tokens=400_000, completion_tokens=100_000)
    assert exc_info.value.blocked["error_category"] == "budget_exhausted"
    assert ledger.summary("p")["request_count"] == 1


def test_ledger_refuses_unregistered_profile():
    with pytest.raises(ValueError):
        UsageLedger().record("ghost", request_id="r", model_snapshot="m",
                             prompt_tokens=0, completion_tokens=0)


# ---------------------------------------------------------------------------
# 9. package hygiene — no HTTP import anywhere, no env read anywhere
# ---------------------------------------------------------------------------

_FORBIDDEN_IMPORT_ROOTS = {"urllib", "urllib3", "requests", "httpx",
                           "aiohttp", "http", "socket", "ssl"}
# The transport seam is the ONLY place an HTTP client may ever appear (at a
# later user-approved activation stage); in this zero-cost stage even the
# seam modules import none, so the assertion holds package-wide.
_SEAM_MODULES: set[str] = set()


def _module_import_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None and node.level == 0:
                roots.add(node.module.split(".")[0])
    return roots


def test_no_http_library_imported_anywhere_in_package():
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        if path.name in _SEAM_MODULES:
            continue
        offending = _module_import_roots(path) & _FORBIDDEN_IMPORT_ROOTS
        assert not offending, f"{path.name} imports {sorted(offending)}"


def _environment_access_sites(path: Path) -> list[str]:
    """AST scan for actual environment access: an `os` import, any
    `.environ`/`.environb` attribute, or any `getenv` reference. Docstrings
    merely MENTIONING the words do not count — code does."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    sites: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "os":
                    sites.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] == "os":
                sites.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Attribute):
            if node.attr in {"environ", "environb", "getenv", "getenvb"}:
                sites.append(f"attribute .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in {"getenv", "environ"}:
                sites.append(f"name {node.id}")
    return sites


def test_no_environment_read_anywhere_in_package():
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        sites = _environment_access_sites(path)
        assert not sites, f"{path.name} touches the environment: {sites}"


def test_package_does_not_import_any_runtime_tcb_program_for_execution():
    # The scaffold may read constants/functions from call_parameters (the
    # frozen parameter authority) but must not import the runner, verifier,
    # RPC client, worker, adapter, or preconsume/ledger modules.
    forbidden = {"generation_rpc", "marble_adapter", "preconsume_state",
                 "preflight_ledger", "preflight_runtime_ledger",
                 "local_generation", "runtime_env_guard"}
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not (set(node.module.split(".")) & forbidden), (
                    f"{path.name} imports TCB module {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (set(alias.name.split(".")) & forbidden), (
                        f"{path.name} imports TCB module {alias.name}")


def test_mock_generate_override_delegates_to_base(registry):
    # MockProvider.generate only records, then delegates: the base gate still
    # fires (proven by the ceiling refusal running through MockProvider), and
    # the base request log sees every request.
    eng = registry.get("engineering_llama_candidates")
    mock = MockProvider(eng)
    mock.generate(_request(eng.profile_id))
    assert mock.request_log == [("req-0001", "agent_act")]
