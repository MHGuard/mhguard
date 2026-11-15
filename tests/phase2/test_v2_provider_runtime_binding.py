"""Section 10 — provider runtime integration into the gen_client seam.

Every path here is in-process: no network, no model load, no subprocess, no
environment read, no key, no cost. The only provider CONSTRUCTED anywhere in
this file is ``MockProvider``.

The suite is organised as the order requires:

* the seam fits (proven against the real adapter's AST, not by assertion);
* the scientific response fields are recorded per request;
* a SCIENTIFIC profile fails closed with BLOCKED_MISSING_PROVIDER_EVIDENCE;
* absent token usage is NEVER recorded as zero (gap-audit finding **i**);
* key handling — POSITIVE leak fixtures that would catch a leak if one existed;
* the Llama/local profile stays engineering-only.
"""
from __future__ import annotations

import ast
import sys
from dataclasses import fields as dataclass_fields
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "phase2"))  # existing test convention

from call_parameters import resolve  # noqa: E402
from providers import runtime_binding as rb  # noqa: E402
from providers.artifact_hygiene import (  # noqa: E402
    EnvironmentReadForbidden, KeyMaterialLeak, assert_artifact_key_free,
    assert_no_environment_read, environment_reads, presence_boolean,
    scan_for_key_material)
from providers.contract import GenerationResponse  # noqa: E402
from providers.mock_provider import (MOCK_MODEL_SNAPSHOT,  # noqa: E402
                                     MockProvider)
from providers.profiles import ModelProfile, load_profiles  # noqa: E402
from providers.runtime_binding import (  # noqa: E402
    BlockedMissingProviderEvidence, ProviderEligibilityError,
    ProviderGenClient, ProviderGenResponse, ProviderRunBlocked,
    ProviderStageNotEnabled, missing_scientific_evidence,
    seam_response_surface)
from providers.usage_accounting_v2 import (  # noqa: E402
    UsageEvidenceAbsentUnderBudget, UsageEvidenceContradiction, UsageLedgerV2,
    UsageObservation)

MARBLE_ADAPTER = REPO / "src" / "phase2" / "marble_adapter.py"
GENERATION_RPC = REPO / "src" / "phase2" / "generation_rpc.py"

NEW_MODULES = (
    REPO / "src" / "phase2" / "providers" / "runtime_binding.py",
    REPO / "src" / "phase2" / "providers" / "artifact_hygiene.py",
    REPO / "src" / "phase2" / "providers" / "usage_accounting_v2.py",
)

# A synthetic key-shaped value used ONLY as a positive control. It is not a
# real key, is never sent anywhere, and exists so the leak fixtures can prove
# they would catch one.
FAKE_KEY_VALUE = "sk-" + "A" * 32


def _mock_profile(profile_id: str = "mock_dry_double", **extra) -> ModelProfile:
    raw = {"provider": "mock", "scientific_result_eligible": False}
    raw.update(extra)
    return ModelProfile(profile_id=profile_id, provider="mock", raw=raw)


def _client(**kwargs) -> ProviderGenClient:
    profile = kwargs.pop("profile", None) or _mock_profile()
    canned = kwargs.pop("canned", None)
    return ProviderGenClient(MockProvider(profile, canned=canned), **kwargs)


def _call(call_class: str = "agent_act"):
    spec = {"agent_act": (512, 0.0, None),
            "planner_summarize_output": (2048, 0.0, None),
            "session_summary": (512, 0.0, None)}[call_class]
    return resolve(call_class, *spec)


# --------------------------------------------------------------------------
# 1. The seam fits — proven against the real adapter, not asserted
# --------------------------------------------------------------------------
def _attrs_read_on(source_path: Path, func_name: str, var: str) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == var):
                    found.add(sub.attr)
    return found


def test_seam_surface_matches_what_the_real_adapter_reads():
    """F-SMOKE-PATH-01 lesson: a seam only CLAIMED to fit is not a seam."""
    actual = _attrs_read_on(MARBLE_ADAPTER, "_generate", "r")
    assert actual, "no attribute reads found on the generation result"
    assert actual == set(seam_response_surface()), (
        "marble_adapter._generate reads a different attribute set than the "
        f"declared seam surface: adapter={sorted(actual)} "
        f"declared={sorted(seam_response_surface())}")


def test_provider_response_supplies_every_seam_attribute():
    names = {f.name for f in dataclass_fields(ProviderGenResponse)}
    missing = set(seam_response_surface()) - names
    assert not missing, f"ProviderGenResponse lacks seam attributes: {missing}"


def test_client_supplies_the_gen_client_methods_the_runner_uses():
    for method in ("generate", "manifest", "close", "__enter__", "__exit__"):
        assert callable(getattr(ProviderGenClient, method, None)), method


def test_generate_signature_matches_the_existing_client():
    """Same parameter names, so the adapter's keyword call site still binds."""
    tree = ast.parse(GENERATION_RPC.read_text(encoding="utf-8"))
    existing = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "generate":
            existing = [a.arg for a in node.args.args]
    assert existing is not None
    import inspect
    ours = list(inspect.signature(ProviderGenClient.generate).parameters)
    assert ours[: len(existing)] == existing, (existing, ours)


def test_client_is_a_context_manager_and_holds_no_subprocess():
    with _client() as client:
        assert client.manifest()["n_requests"] == 0
    # close() is a no-op precisely because nothing was opened.
    assert _client().close() is None


# --------------------------------------------------------------------------
# 2. Scientific response fields recorded per request
# --------------------------------------------------------------------------
def test_transcript_records_every_required_scientific_field():
    client = _client()
    client.generate([{"role": "user", "content": "hello"}], call=_call())
    entry = client.transcript[0]
    for key in ("request_id", "model_snapshot", "finish_reason",
                "prompt_tokens", "completion_tokens", "call_class",
                "request_payload_sha256", "parameter_observability",
                "effective_max_output_tokens", "effective_temperature",
                "usage_source", "retry_count", "fallback_used"):
        assert key in entry, key
    assert entry["model_snapshot"] == MOCK_MODEL_SNAPSHOT
    assert entry["call_class"] == "agent_act"
    assert len(entry["request_payload_sha256"]) == 64
    assert entry["retry_count"] == 0 and entry["fallback_used"] is False


def test_response_carries_call_class_and_payload_hash():
    client = _client()
    response = client.generate([{"role": "user", "content": "x"}], call=_call())
    assert isinstance(response, ProviderGenResponse)
    assert response.call_class == "agent_act"
    assert len(response.request_payload_sha256) == 64
    assert response.finish_reason == "mock_stop"
    assert response.scientific_result_eligible is False


def test_payload_hash_is_deterministic_and_content_sensitive():
    a = _client().generate([{"role": "user", "content": "x"}], call=_call())
    b = _client().generate([{"role": "user", "content": "x"}], call=_call())
    c = _client().generate([{"role": "user", "content": "y"}], call=_call())
    assert a.request_payload_sha256 == b.request_payload_sha256
    assert a.request_payload_sha256 != c.request_payload_sha256


def test_full_message_list_is_forwarded_and_the_single_message_case_recorded():
    client = _client()
    client.generate([{"role": "user", "content": "only one"}], call=_call())
    client.generate([{"role": "system", "content": "persona"},
                     {"role": "user", "content": "transcript"}], call=_call())
    assert client.transcript[0]["n_messages"] == 1
    assert client.transcript[0]["upstream_single_message"] is True
    assert client.transcript[1]["n_messages"] == 2
    assert client.transcript[1]["upstream_single_message"] is False
    assert client.provider.requests[1].messages[1].content == "transcript"
    manifest = client.manifest()
    assert manifest["single_message_forwarding_requests"] == 1
    assert manifest["known_unrepaired_defects"][0]["status"] == "RECORDED_NOT_REPAIRED"


def test_unknown_call_class_and_missing_call_fail_closed():
    client = _client()
    with pytest.raises(Exception):
        client.generate([{"role": "user", "content": "x"}], call=None)
    from call_parameters import CallParameterViolation
    with pytest.raises(CallParameterViolation):
        resolve("not_a_class", 512, 0.0, None)


def test_empty_message_list_is_refused():
    with pytest.raises(Exception):
        _client().generate([], call=_call())


def test_no_retry_and_no_fallback_anywhere_in_the_binding_source():
    src = (REPO / "src" / "phase2" / "providers" / "runtime_binding.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            # No loop may enclose a provider.generate call (a retry loop).
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Attribute) and sub.attr == "generate"):
                    raise AssertionError("provider.generate is inside a loop")


# --------------------------------------------------------------------------
# 3. SCIENTIFIC profile -> BLOCKED_MISSING_PROVIDER_EVIDENCE
# --------------------------------------------------------------------------
def _response(**overrides) -> GenerationResponse:
    base = dict(
        request_id="req-000001", provider="openai",
        model_snapshot="gpt-4o-mini-2024-07-18", provider_request_id="chatcmpl-1",
        text="answer", tool_call=None,
        effective_max_output_tokens=None, effective_temperature=None,
        effective_top_p=None, parameter_observability="provider_unobservable",
        top_p_normalized=False, top_p_normalization_basis=None,
        parameter_mismatch=False, prompt_tokens=11, completion_tokens=3,
        total_tokens=14, usage_source="provider_reported", latency_s=0.1,
        finish_reason="stop", cap_reached=False, finish_status="ok",
        error_category=None, error_detail_sha256=None, retry_count=0,
        fallback_used=False, local_extensions={})
    base.update(overrides)
    return GenerationResponse(**base)


def _request(request_id: str = "req-000001"):
    from providers.contract import Message, build_request
    return build_request(request_id=request_id, call_class="agent_act",
                         model_profile_id="p",
                         messages=[Message(role="user", content="x")],
                         requested_max_output_tokens=512,
                         requested_temperature=0.0, requested_top_p=None)


def test_complete_response_has_no_missing_scientific_evidence():
    assert missing_scientific_evidence(_request(), _response()) == ()


@pytest.mark.parametrize("overrides,expected", [
    ({"request_id": "req-999999"}, "request_id"),
    ({"model_snapshot": ""}, "model_snapshot"),
    ({"finish_reason": ""}, "finish_reason"),
    ({"prompt_tokens": None, "completion_tokens": None, "total_tokens": None,
      "usage_source": "absent"}, "prompt_tokens"),
    ({"prompt_tokens": None}, "prompt_tokens"),
    ({"completion_tokens": None}, "completion_tokens"),
])
def test_each_missing_scientific_field_is_named(overrides, expected):
    missing = missing_scientific_evidence(_request(), _response(**overrides))
    assert expected in missing, (overrides, missing)


def test_absent_usage_is_missing_evidence_even_though_zero_would_parse():
    """usage_source='absent' and a provider-reported 0 are different facts."""
    absent = _response(prompt_tokens=None, completion_tokens=None,
                       total_tokens=None, usage_source="absent")
    real_zero = _response(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    assert "prompt_tokens" in missing_scientific_evidence(_request(), absent)
    assert missing_scientific_evidence(_request(), real_zero) == ()


def test_verified_observability_without_effective_values_is_missing_evidence():
    bad = _response(parameter_observability="verified",
                    effective_max_output_tokens=512, effective_temperature=0.0)
    assert missing_scientific_evidence(_request(), bad) == ()
    # A 'verified' claim with no echoed values cannot be constructed at all
    # (the contract dataclass refuses it), which is the stronger guarantee.
    from providers.contract import ProviderContractViolation
    with pytest.raises(ProviderContractViolation):
        _response(parameter_observability="verified")


def test_scientific_policy_over_a_mock_is_refused_at_construction():
    profile = _mock_profile("mock_pretending_scientific",
                            scientific_result_eligible=True)
    with pytest.raises(ProviderEligibilityError):
        ProviderGenClient(MockProvider(profile), evidence_policy="scientific")


def test_scientific_branch_raises_blocked_missing_provider_evidence(monkeypatch):
    """Drive the real generate() down the SCIENTIFIC branch with a mock.

    The stage gates are monkeypatched to SIMULATE a future enabled stage; the
    provider is still the in-process MockProvider, so there is no network, no
    key and no cost. What is under test is that the branch fails closed rather
    than recording the mock's absent usage as zero.
    """
    monkeypatch.setattr(rb, "SCIENTIFIC_ELIGIBLE_PROVIDERS", frozenset({"mock"}))
    profile = _mock_profile("simulated_scientific", scientific_result_eligible=True)
    client = ProviderGenClient(MockProvider(profile), evidence_policy="scientific")
    with pytest.raises(BlockedMissingProviderEvidence) as excinfo:
        client.generate([{"role": "user", "content": "x"}], call=_call())
    blocked = excinfo.value.blocked
    assert blocked["reason_code"] == "BLOCKED_MISSING_PROVIDER_EVIDENCE"
    assert "prompt_tokens" in blocked["missing_fields"]
    assert blocked["usage_source"] == "absent"
    # Evidence is preserved: the attempt is recorded, not swallowed.
    assert client.transcript[0]["usage_source"] == "absent"
    assert client.blocked[0] == blocked
    assert client.manifest()["blocked"][0]["reason_code"] == (
        "BLOCKED_MISSING_PROVIDER_EVIDENCE")


def test_provider_error_is_a_structured_blocked_outcome(monkeypatch):
    client = _client()
    call = _call()
    over_ceiling = type(call)(call_class="agent_act", max_new_tokens=99999,
                              temperature=0.0, top_p=None,
                              upstream_requested={"max_token_num": 99999,
                                                  "temperature": 0.0,
                                                  "top_p": None},
                              mismatch=False, is_finalization=False)
    with pytest.raises(ProviderRunBlocked) as excinfo:
        client.generate([{"role": "user", "content": "x"}], call=over_ceiling)
    assert excinfo.value.blocked["error_category"] == "ceiling_refused"
    assert excinfo.value.blocked["retry_count"] == 0
    assert excinfo.value.blocked["fallback_used"] is False


def test_only_mock_is_enabled_at_this_stage():
    assert rb.ENABLED_PROVIDERS_THIS_STAGE == frozenset({"mock"})
    assert "mock" not in rb.SCIENTIFIC_ELIGIBLE_PROVIDERS


def test_binding_a_non_enabled_provider_is_refused(monkeypatch):
    profile = _mock_profile()
    monkeypatch.setattr(rb, "ENABLED_PROVIDERS_THIS_STAGE", frozenset())
    with pytest.raises(ProviderStageNotEnabled):
        ProviderGenClient(MockProvider(profile))


# --------------------------------------------------------------------------
# 4. Absent usage is never zero (gap-audit finding i)
# --------------------------------------------------------------------------
def test_absent_usage_reaches_the_transcript_as_null_not_zero():
    client = _client()
    client.generate([{"role": "user", "content": "x"}], call=_call())
    entry = client.transcript[0]
    assert entry["prompt_tokens"] is None and entry["completion_tokens"] is None
    assert entry["usage_source"] == "absent"
    assert entry["usage_reported"] is False
    assert client.manifest()["usage_totals_are_lower_bound"] is True


def test_usage_observation_refuses_the_contradictions():
    with pytest.raises(UsageEvidenceContradiction):
        UsageObservation(prompt_tokens=0, completion_tokens=0, usage_source="absent")
    with pytest.raises(UsageEvidenceContradiction):
        UsageObservation(prompt_tokens=None, completion_tokens=None,
                         usage_source="provider_reported")


def test_ledger_v2_distinguishes_absence_from_a_reported_zero():
    ledger = UsageLedgerV2()
    ledger.register_profile("p")
    ledger.record("p", request_id="a", model_snapshot="m",
                  usage=UsageObservation(None, None, "absent"))
    ledger.record("p", request_id="b", model_snapshot="m",
                  usage=UsageObservation(0, 0, "provider_reported"))
    entries = ledger.entries("p")
    assert entries[0].prompt_tokens is None and entries[0].usage_source == "absent"
    assert entries[1].prompt_tokens == 0
    assert entries[0].to_record() != entries[1].to_record()
    summary = ledger.summary("p")
    assert summary["requests_with_absent_usage"] == 1
    assert summary["totals_are_lower_bound"] is True
    assert summary["request_count"] == 2


def test_token_budget_cannot_be_enforced_over_unreported_usage():
    ledger = UsageLedgerV2()
    ledger.register_profile("p", hard_budget_tokens=1000)
    with pytest.raises(UsageEvidenceAbsentUnderBudget) as excinfo:
        ledger.record("p", request_id="a", model_snapshot="m",
                      usage=UsageObservation(None, None, "absent"))
    blocked = excinfo.value.blocked
    assert blocked["recorded"] is False
    assert blocked["error_category"] is None
    assert blocked["proposed_error_category"] == "usage_evidence_absent"
    assert blocked["enum_extension_status"] == "PROPOSED_PENDING_USER_RATIFICATION"
    assert ledger.summary("p")["request_count"] == 0


def test_request_budget_still_works_without_usage_reports():
    ledger = UsageLedgerV2()
    ledger.register_profile("p", hard_budget_requests=1)
    ledger.record("p", request_id="a", model_snapshot="m",
                  usage=UsageObservation(None, None, "absent"))
    from providers.usage_accounting_v2 import UsageBudgetBlockedV2
    with pytest.raises(UsageBudgetBlockedV2):
        ledger.record("p", request_id="b", model_snapshot="m",
                      usage=UsageObservation(None, None, "absent"))


def test_predecessor_ledger_is_untouched_and_still_coerces():
    """The 1st-scaffold module is RETAINED byte-identical, defect included."""
    src = (REPO / "src" / "phase2" / "providers" / "usage_ledger.py").read_text()
    assert "response.prompt_tokens or 0" in src
    successor = (REPO / "src" / "phase2" / "providers"
                 / "usage_accounting_v2.py").read_text()
    # The phrase appears in the successor's docstring as a CITATION of the
    # defect, so the check is structural (AST) rather than textual.
    tree = ast.parse(successor)
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for value in node.values:
                assert not (isinstance(value, ast.Constant) and value.value == 0), \
                    "an `x or 0` coercion reappeared in the successor ledger"


def test_client_records_into_the_v2_ledger():
    ledger = UsageLedgerV2()
    ledger.register_profile("mock_dry_double", hard_budget_requests=5)
    client = _client(usage_ledger=ledger)
    client.generate([{"role": "user", "content": "x"}], call=_call())
    summary = client.manifest()["usage_ledger_summary"]
    assert summary["request_count"] == 1
    assert summary["requests_with_absent_usage"] == 1
    assert summary["totals_are_lower_bound"] is True


# --------------------------------------------------------------------------
# 5. Key handling — POSITIVE leak fixtures
# --------------------------------------------------------------------------
def test_leak_scanner_catches_a_planted_key_shaped_value():
    findings = scan_for_key_material({"transcript": [{"text": FAKE_KEY_VALUE}]})
    assert findings, "the positive control was not caught"
    assert findings[0].path == "$.transcript[0].text"
    assert findings[0].label == "api-key prefix sk-"


def test_a_finding_never_echoes_the_value_it_found():
    findings = scan_for_key_material({"note": f"Bearer {'B' * 40}"})
    assert findings
    for finding in findings:
        blob = repr(finding.to_record())
        assert "B" * 40 not in blob
    try:
        assert_artifact_key_free({"note": f"Bearer {'B' * 40}"}, context="probe")
    except KeyMaterialLeak as exc:
        assert "B" * 40 not in str(exc)
    else:  # pragma: no cover
        raise AssertionError("assert_artifact_key_free did not fail closed")


def test_sensitively_named_keys_may_only_carry_policy_words():
    assert scan_for_key_material({"api_key": "hunter2xyz"})
    assert not scan_for_key_material({"api_key": None})
    assert not scan_for_key_material({"api_key": "environment_variable_only"})
    assert not scan_for_key_material({"credential_env_var": "SOME_ENV_NAME"})


def test_a_planted_key_in_a_prompt_stops_the_request_before_transport():
    client = _client()
    with pytest.raises(KeyMaterialLeak):
        client.generate([{"role": "user", "content": f"my key is {FAKE_KEY_VALUE}"}],
                        call=_call())
    assert client.provider.transport_invocations == 0, (
        "the payload reached the transport despite carrying key material")


def test_manifest_and_transcript_of_a_clean_run_are_key_free():
    client = _client()
    client.generate([{"role": "user", "content": "ordinary prompt"}], call=_call())
    assert scan_for_key_material(client.manifest()) == ()
    assert scan_for_key_material(client.transcript) == ()


def test_new_modules_cannot_read_the_process_environment():
    for path in NEW_MODULES:
        assert_no_environment_read(path)
        assert environment_reads(path.read_text(encoding="utf-8")) == ()


def test_the_env_read_detector_itself_would_catch_a_read():
    source = "import os\nx = os.environ['SOME_KEY']\n"
    assert environment_reads(source)
    probe = REPO / "src" / "phase2" / "providers" / "runtime_binding.py"
    with pytest.raises(EnvironmentReadForbidden):
        # Prove the assertion fires by feeding it a file that DOES read env.
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(source)
            tmp = fh.name
        try:
            assert_no_environment_read(tmp)
        finally:
            Path(tmp).unlink(missing_ok=True)
    assert probe.exists()


def test_new_modules_import_no_http_or_socket_library():
    forbidden = {"urllib", "urllib3", "requests", "httpx", "aiohttp",
                 "http", "http.client", "socket", "ssl"}
    for path in NEW_MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, path


def test_presence_disclosure_is_a_boolean_only():
    record = presence_boolean(True)
    assert record == {"key_present": True,
                      "disclosure_policy":
                          "boolean_only_never_value_prefix_length_or_hash"}
    assert scan_for_key_material(record) == ()


# --------------------------------------------------------------------------
# 6. The Llama profile stays engineering-only
# --------------------------------------------------------------------------
def test_local_profile_is_engineering_only_and_never_scientific():
    registry = load_profiles()
    llama = registry.get("engineering_llama_candidates")
    assert llama.scientific_result_eligible is False
    assert "gpt_fallback" in llama.raw["forbidden_uses"]
    assert "scientific_main_trajectories" in llama.raw["forbidden_uses"]
    assert llama.raw["promotion_policy"] == "NEVER_AUTOMATIC"


def test_a_scientific_policy_cannot_be_asserted_over_the_local_profile(monkeypatch):
    """Even if the stage enabled local_hf, the profile still refuses."""
    registry = load_profiles()
    llama = registry.get("engineering_llama_candidates")
    monkeypatch.setattr(rb, "ENABLED_PROVIDERS_THIS_STAGE",
                        frozenset({"mock", "local_hf"}))
    monkeypatch.setattr(rb, "SCIENTIFIC_ELIGIBLE_PROVIDERS",
                        frozenset({"openai", "local_hf"}))

    class _LocalDouble(MockProvider):
        provider_name = "local_hf"

    with pytest.raises(ProviderEligibilityError):
        ProviderGenClient(_LocalDouble(llama), evidence_policy="scientific")


def test_scientific_profile_draft_is_not_activated_by_anything_here():
    registry = load_profiles()
    assert registry.status == "DRAFT_UNACTIVATED_SUCCESSOR"
    main = registry.get("scientific_main_gpt4omini")
    assert main.model_snapshot == "gpt-4o-mini-2024-07-18"
    assert main.raw["fallback_allowed"] is False
    assert main.raw["retry_count_must_equal"] == 0
    assert main.raw["api_failure_semantics"] == "STRUCTURED_BLOCKED"
