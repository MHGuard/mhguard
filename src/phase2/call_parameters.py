"""Per-call generation-parameter fidelity (D-GEN-PER-CALL-01, 2026-08-04).

Supersedes the uniform-2048 implementation of D-GEN-BUDGET-02 (which is retained
historically as the SAFETY CEILING, no longer as the effective value).

Principle: MARBLE's call sites already pass their intended generation parameters
into `model_prompting(...)`, and our adapter RECEIVES them. Fidelity therefore
means forwarding what upstream requested, per request, into the frozen
generation RPC -- never overwriting it with a global value. The table below is
the AUDIT of upstream source (file:line for every class), and it is enforced:
a call whose received parameters do not match its audited class, or whose class
cannot be identified at all, FAILS CLOSED rather than falling back to any
default.

Audited from the pinned compatibility runtime (base 8d60fa17 + patch series;
parameter values are byte-identical to pristine upstream for these files):

  base_agent.py   act()                        512 / 0.0 / None   (:216-234)
                  _handle_new_communication_session
                    communicate_to turn        512 / 0.0 / None   (:462-475)
                    closing session summary    512 / 0.0 / None   (:510-525)
                  plan_task()                  512 / 0.0 / None   (:602-631)
                  plan_tasks_for_children()    512 / 0.7 / 1.0    (:713-740)
                  process_children_results()   512 / 0.7 / 1.0    (:768-783)
                  plan_next_agent()            256 / 0.7 / 1.0    (:791-832)
  engine_planner  summarize_output()  [FINAL]  2048 / 0.0 / None  (:424-434)
                  decide_next_step()           256 / 0.3 / 1.0    (:476-486)
                  assign_tasks() variants      512-1024 / 0.7 / 1.0 (:167,:213,:280,:337,:380)

The finalization call (summarize_output) is therefore 2048 / 0.0 exactly as
upstream wrote it -- including temperature 0.0, which the previous global
contract silently overrode with 0.2.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

# Hard safety ceiling (historical D-GEN-BUDGET-02 value). A request ABOVE the
# ceiling is refused -- never clamped, because clamping would silently make
# effective != requested.
MAX_NEW_TOKENS_CEILING = 2048

# call_class -> (max_token_num, temperature, top_p, upstream source)
UPSTREAM_MATRIX: dict[str, dict[str, Any]] = {
    "agent_act": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/agent/base_agent.py:216-234 (act, tool and no-tool variants)",
        "active_in_graph_mode": True},
    "session_reply": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/agent/base_agent.py:462-475 (_handle_new_communication_session, "
                  "forced communicate_to turn)",
        "active_in_graph_mode": True},
    "session_summary": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/agent/base_agent.py:510-525 (closing untooled session summary)",
        "active_in_graph_mode": True},
    "planner_summarize_output": {
        "max_token_num": 2048, "temperature": 0.0, "top_p": None,
        "source": "marble/engine/engine_planner.py:424-434 (summarize_output; the "
                  "evaluator-bound FINALIZATION call)",
        "active_in_graph_mode": True, "is_finalization": True},
    "planner_decide_next_step": {
        "max_token_num": 256, "temperature": 0.3, "top_p": 1.0,
        "source": "marble/engine/engine_planner.py:476-486 (decide_next_step)",
        "active_in_graph_mode": True},
    "agent_plan_task": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/agent/base_agent.py:602-631 (plan_task)",
        "active_in_graph_mode": True},
    # Audited but not observed on the graph_coordinate path in the executed
    # smoke; kept so that if MARBLE ever routes through them, they classify
    # instead of failing as unknown -- their parameters are still upstream's.
    "agent_plan_tasks_for_children": {
        "max_token_num": 512, "temperature": 0.7, "top_p": 1.0,
        "source": "marble/agent/base_agent.py:713-740", "active_in_graph_mode": False},
    "agent_process_children_results": {
        "max_token_num": 512, "temperature": 0.7, "top_p": 1.0,
        "source": "marble/agent/base_agent.py:768-783", "active_in_graph_mode": False},
    "agent_plan_next_agent": {
        "max_token_num": 256, "temperature": 0.7, "top_p": 1.0,
        "source": "marble/agent/base_agent.py:791-832", "active_in_graph_mode": False},
}

# Stop-sequence configuration: upstream passes none at any audited call site
# (model_prompting exposes no stop parameter). Hash pins that fact.
STOP_CONFIGURATION: dict[str, Any] = {"stop_sequences": None,
                                      "source": "no audited call site passes stop sequences"}

# EVIDENCE_FIRST_DELIBERATION_V2 call classes. These are the call sites of the
# V2 runtime copy (.research/local/marble_runtime_efd_v2, marble/communication/
# evidence_first.py), with the approved proposal values dialogue_max_tokens=512
# and note_max_tokens=256 at temperature 0.0. They are a SEPARATE table so that
# ``UPSTREAM_MATRIX`` and ``matrix_sha256()`` -- cell-identity inputs of the
# frozen P3 records -- are byte-identical to before; ``efd_v2_matrix_sha256``
# pins this table on its own.
EFD_V2_MATRIX: dict[str, dict[str, Any]] = {
    "efd_local_read": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/communication/evidence_first.py observe_local "
                  "(authorized read decision; dialogue_max_tokens)",
        "active_in_graph_mode": True},
    # note_max_tokens: the spec's proposal value 256 truncated 8/8 round-end
    # refresh notes in the live smoke (finish_reason=length), i.e. the planner
    # received reports cut mid-sentence. Raised to 512 for the pilot and
    # recorded as a measured adjustment of a proposal value (spec section 3).
    "efd_working_note": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/communication/evidence_first.py observe_local "
                  "(tool result re-entered; note_max_tokens)",
        "active_in_graph_mode": True},
    "efd_contact_decision": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/communication/evidence_first.py choose_contact "
                  "(start/skip; dialogue_max_tokens)",
        "active_in_graph_mode": True},
    "efd_session_decision": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/communication/evidence_first.py run_session "
                  "(read/send/end; dialogue_max_tokens)",
        "active_in_graph_mode": True},
    "efd_refresh_assessment": {
        "max_token_num": 512, "temperature": 0.0, "top_p": None,
        "source": "marble/communication/evidence_first.py refresh_assessment "
                  "(round-end note; note_max_tokens)",
        "active_in_graph_mode": True},
}
assert not set(EFD_V2_MATRIX) & set(UPSTREAM_MATRIX)


def known_call_classes() -> frozenset[str]:
    """Every resolvable call class: the audited upstream matrix plus the V2
    extension table. An unknown class still fails closed in ``resolve``."""
    return frozenset(UPSTREAM_MATRIX) | frozenset(EFD_V2_MATRIX)


def _spec_for(call_class: str) -> dict[str, Any] | None:
    if call_class in UPSTREAM_MATRIX:
        return UPSTREAM_MATRIX[call_class]
    return EFD_V2_MATRIX.get(call_class)


def matrix_sha256() -> str:
    payload = json.dumps({"matrix": UPSTREAM_MATRIX, "ceiling": MAX_NEW_TOKENS_CEILING,
                          "stop": STOP_CONFIGURATION}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def efd_v2_matrix_sha256() -> str:
    payload = json.dumps({"matrix": EFD_V2_MATRIX, "ceiling": MAX_NEW_TOKENS_CEILING,
                          "stop": STOP_CONFIGURATION}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def stop_configuration_sha256() -> str:
    return hashlib.sha256(json.dumps(STOP_CONFIGURATION, sort_keys=True).encode()).hexdigest()


class CallParameterViolation(Exception):
    """Unknown call class or parameter mismatch. Fail closed -- never fall back
    to a default parameter set."""


@dataclass
class ResolvedCall:
    call_class: str
    max_new_tokens: int
    temperature: float
    top_p: float | None
    upstream_requested: dict[str, Any]
    mismatch: bool
    is_finalization: bool

    def rpc_fields(self) -> dict[str, Any]:
        return {
            "call_class": self.call_class,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "upstream_requested_max_new_tokens":
                self.upstream_requested["max_token_num"],
            "upstream_requested_temperature": self.upstream_requested["temperature"],
            "upstream_requested_top_p": self.upstream_requested["top_p"],
            "stop_configuration_sha256": stop_configuration_sha256(),
            "parameter_mismatch": self.mismatch,
        }


def resolve(call_class: str, max_token_num: Any, temperature: Any,
            top_p: Any) -> ResolvedCall:
    """Resolve the effective parameters for one upstream call.

    `max_token_num` / `temperature` / `top_p` are the values upstream ACTUALLY
    passed into model_prompting (our adapter receives them). They must match
    the audited matrix for the class; the effective values are the received
    ones. Any deviation raises -- there is no fallback and no clamping.
    """
    expect = _spec_for(call_class)
    if expect is None:
        raise CallParameterViolation(
            f"unknown call class {call_class!r}: refusing to guess generation "
            "parameters (no 0.2/2048 fallback exists)")
    received = {"max_token_num": max_token_num, "temperature": temperature,
                "top_p": top_p}
    mismatch = (max_token_num != expect["max_token_num"]
                or temperature != expect["temperature"]
                or top_p != expect["top_p"])
    if mismatch:
        raise CallParameterViolation(
            f"call class {call_class!r} received parameters {received} but the "
            f"audited upstream source ({expect['source']}) specifies "
            f"{{'max_token_num': {expect['max_token_num']}, 'temperature': "
            f"{expect['temperature']}, 'top_p': {expect['top_p']}}}; failing "
            "closed rather than forwarding unaudited values")
    if int(max_token_num) > MAX_NEW_TOKENS_CEILING:
        raise CallParameterViolation(
            f"call class {call_class!r} requests {max_token_num} tokens, above "
            f"the safety ceiling {MAX_NEW_TOKENS_CEILING}; refused (not clamped, "
            "because clamping would silently make effective != requested)")
    return ResolvedCall(
        call_class=call_class, max_new_tokens=int(max_token_num),
        temperature=float(temperature),
        top_p=(None if top_p is None else float(top_p)),
        upstream_requested=received, mismatch=False,
        is_finalization=bool(expect.get("is_finalization")))
