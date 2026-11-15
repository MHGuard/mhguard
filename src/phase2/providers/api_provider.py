"""OpenAI chat-completions provider scaffold (contract Sections 3-5).

Zero-cost stage: this module builds request payloads and parses responses,
but its transport is INJECTED and the DEFAULT transport
(:func:`forbidden_network_transport`) RAISES ``NetworkForbiddenError`` — no
HTTP library is imported anywhere in this package, no socket is opened, no
real API call is possible.

Credential contract (Section 5, normative):

* the provider knows only the NAME of an environment variable (held in the
  profile config / loader defaults). It NEVER reads the variable in this
  stage — this module never touches the process environment: no ``os``
  import and no environment access exists in its code (asserted by AST test);
* no attribute of this class holds key material (there is nothing to hold);
* ``repr``/``str`` are explicitly defined and contain neither key material
  (none exists) nor the env-var name;
* the payload built for the wire contains NO auth material: authentication
  headers are the transport's concern at a later, separately user-approved
  activation stage.
"""
from __future__ import annotations

import json

from typing import Any, Mapping, NoReturn

from .base import GenerationProvider, Transport
from .contract import (GenerationRequest, GenerationResponse,
                       NetworkForbiddenError, ProviderContractViolation,
                       make_error_response)
from .profiles import ModelProfile

# finish_reason value with which the chat-completions API signals a length
# cutoff; recorded as the BASIS for cap_reached (never inferred silently).
_LENGTH_CUTOFF_FINISH_REASON = "length"

# ---------------------------------------------------------------------------
# provider -> internal tool-call normalization (R22-5M)
# ---------------------------------------------------------------------------
# THE BOUNDARY, AND WHY IT IS EXACTLY ONE PLACE.
#
# The chat-completions wire shape for a tool call is
#
#     {"id": ..., "type": "function",
#      "function": {"name": <str>, "arguments": <a JSON *string*>}}
#
# while every consumer in this repository reads ONE other shape --
# ``{"name": <str>, "parameters": <object>}`` -- documented at
# ``src/phase2/local_generation.py:53`` and subscripted WITHOUT a ``.get()``
# at ``src/phase2/marble_adapter.py:516-517``.
#
# R22-5L measured the cost of shipping the two unconverted. All 25 agent
# actions of the one paid provider run raised ``KeyError('parameters')``
# inside ``marble.engine``; ``BaseAgent.send_message`` therefore never ran,
# no ``actor_message`` was ever emitted, and the wired, healthy canonical
# collector recorded ZERO rows. The scripted path was unaffected because the
# scripted worker already emits the internal shape
# (``scripts/phase2/generation_worker.py:221``), which is precisely why a dry
# run could not have caught it.
#
# The conversion lives HERE, at the provider boundary, and NOT additionally
# in the adapter: a second, tolerant parser downstream is how the two shapes
# drifted apart unnoticed in the first place. Everything this function
# refuses is returned as a typed ``malformed_response`` -- a ``KeyError``
# never again reaches MARBLE.

#: JSON-Schema primitive -> the Python types that satisfy it. ``bool`` is
#: excluded from the numeric rows on purpose: ``isinstance(True, int)`` is
#: True in Python, and silently accepting ``true`` where an integer is
#: required is the kind of near-miss this check exists to catch.
_JSON_TYPE_TO_PYTHON: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
    "null": (type(None),),
}


class ToolCallContractViolation(ValueError):
    """A provider tool call that cannot become the internal shape.

    Structural and message-only by construction: it names the offending
    FIELD or the selected tool, never an argument value, the response text,
    or any reasoning content.
    """


def _offered_tool_parameter_schemas(
        request: GenerationRequest) -> dict[str, Mapping[str, Any]]:
    """``name -> the JSON-Schema ``parameters`` block`` for the tools THIS
    request actually offered.

    The offered set is the request's own, so a tool the request never
    offered is not a valid selection however well-formed the call looks.
    """
    offered: dict[str, Mapping[str, Any]] = {}
    for tool in (request.tools or ()):
        fn = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(fn, Mapping):
            continue
        name = fn.get("name")
        if isinstance(name, str) and name:
            params = fn.get("parameters")
            offered[name] = params if isinstance(params, Mapping) else {}
    return offered


def _validate_against_offered_schema(name: str, parameters: Mapping[str, Any],
                                     schema: Mapping[str, Any]) -> None:
    """The MINIMUM check that stops the failure R22-5L actually produced.

    ``marble/agent/base_agent.py:256-257`` subscripts
    ``function_args["target_agent_id"]`` and ``["message"]`` directly, and
    ``marble/engine/engine.py:254`` catches the resulting ``KeyError`` with a
    branch that prints "not found in the graph" -- so a missing required
    argument is reported as a *missing agent*. Refusing here keeps that
    mislabelled failure out of the engine entirely.

    This is deliberately NOT a JSON-Schema engine: only ``required`` presence
    and the declared primitive ``type`` of the declared properties are
    checked, because those are the two things the paid run showed can go
    wrong. Unknown keywords are ignored rather than enforced.

    ``required`` IS INTERSECTED WITH ``properties`` (user decision
    D-R22-5M-REQUIRED-INTERSECT-PROPERTIES-01), because upstream MARBLE ships
    one schema that is self-contradictory. Measured in the patched runtime:

      new_communication_session  properties {target_agent_id, message}
                                 required   {target_agent_id, message}
                                 read at    base_agent.py:256-257  -> BOTH

      communicate_to             properties {message}
                                 required   {target_agent_id, message}
                                 additionalProperties false
                                 read at    base_agent.py:488      -> message

    ``communicate_to`` therefore REQUIRES a field it does not define and
    forbids adding, and MARBLE supplies ``target_agent_id`` itself from
    ``session_other_agent_id``. A conforming model cannot satisfy that, so
    enforcing it literally would refuse every session reply and produce the
    R22-5L zero-delivery outcome by a new route. Enforcing a condition the
    request can never satisfy is a defect, not a safeguard
    (``.claude/rules/09-minimal-validation.md``); the intersection keeps the
    check that stops the REAL failure and drops only the unsatisfiable half.
    No tool name is hard-coded here -- the rule is structural.
    """
    properties = schema.get("properties")
    required = schema.get("required")
    if isinstance(required, (list, tuple)):
        declared = (set(properties) if isinstance(properties, Mapping)
                    else set())
        missing = [f for f in required
                   if isinstance(f, str) and f in declared
                   and f not in parameters]
        if missing:
            raise ToolCallContractViolation(
                f"tool {name!r} is missing required argument(s) "
                f"{sorted(missing)!r} declared by the schema this request "
                "offered")
    if not isinstance(properties, Mapping):
        return
    for field_name, value in parameters.items():
        spec = properties.get(field_name)
        if not isinstance(spec, Mapping):
            continue
        declared = spec.get("type")
        if not isinstance(declared, str):
            continue
        allowed = _JSON_TYPE_TO_PYTHON.get(declared)
        if allowed is None:
            continue
        if declared in ("integer", "number") and isinstance(value, bool):
            raise ToolCallContractViolation(
                f"tool {name!r} argument {field_name!r} is a boolean where "
                f"the offered schema declares {declared!r}")
        if not isinstance(value, allowed):
            raise ToolCallContractViolation(
                f"tool {name!r} argument {field_name!r} is "
                f"{type(value).__name__!r} where the offered schema declares "
                f"{declared!r}")


def normalize_openai_tool_calls(
        raw_tool_calls: Any,
        offered: Mapping[str, Mapping[str, Any]]) -> dict | None:
    """Wire shape -> the internal ``{"name", "parameters"}`` contract.

    Returns ``None`` when the response carried no tool call at all (a plain
    text answer, which is a normal outcome). Raises
    :class:`ToolCallContractViolation` for everything else that cannot be
    represented, so the caller can turn it into one typed
    ``malformed_response``.

    PARALLEL CALLS ARE REFUSED, NOT TRUNCATED. ``GenerationResponse`` carries
    a single ``tool_call``, and R22-5L returned 66 tool calls across 25
    ``agent_act`` responses -- 21 of the 25 carried more than one. Taking
    ``tool_calls[0]`` would have silently discarded 41 real messages and
    reported success. The request now pins ``parallel_tool_calls: false``
    (see :meth:`OpenAIChatCompletionsProvider.build_payload`); a response
    that still carries several is a contract violation, and designing a
    multi-call execution engine is a separate, unauthorised piece of work.
    """
    if raw_tool_calls is None:
        return None
    if not isinstance(raw_tool_calls, (list, tuple)):
        raise ToolCallContractViolation(
            f"tool_calls is {type(raw_tool_calls).__name__!r}, not a list")
    if not raw_tool_calls:
        return None
    if len(raw_tool_calls) > 1:
        raise ToolCallContractViolation(
            f"the response carries {len(raw_tool_calls)} tool calls; the "
            "internal contract represents exactly one, and the request pins "
            "parallel_tool_calls=false. Refusing rather than silently "
            "keeping the first and discarding the rest")

    call = raw_tool_calls[0]
    if not isinstance(call, Mapping):
        raise ToolCallContractViolation(
            f"tool call is {type(call).__name__!r}, not an object")
    function = call.get("function")
    if not isinstance(function, Mapping):
        raise ToolCallContractViolation(
            "tool call has no 'function' object"
            if function is None else
            f"tool call 'function' is {type(function).__name__!r}, "
            "not an object")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ToolCallContractViolation(
            "tool call 'function.name' is missing or not a non-empty string")
    if name not in offered:
        # Bounded rendering of a MODEL-chosen token: a short identifier, never
        # the arguments, the text or any reasoning.
        raise ToolCallContractViolation(
            f"tool call selects {name[:64]!r}, which this request did not "
            f"offer; offered: {sorted(offered)!r}")

    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        raise ToolCallContractViolation(
            f"tool {name!r} arguments are {type(arguments).__name__!r}; the "
            "chat-completions contract carries them as a JSON string")
    try:
        parameters = json.loads(arguments)
    except (ValueError, TypeError) as exc:
        # The argument BYTES are never echoed: only the parser's structural
        # complaint, which carries no model content.
        raise ToolCallContractViolation(
            f"tool {name!r} arguments are not valid JSON "
            f"({type(exc).__name__})") from exc
    if not isinstance(parameters, dict):
        raise ToolCallContractViolation(
            f"tool {name!r} arguments decode to "
            f"{type(parameters).__name__!r}, not a JSON object")

    _validate_against_offered_schema(name, parameters, offered[name])
    return {"name": name, "parameters": parameters}


#: EVIDENCE_FIRST_DELIBERATION_V2 opt-in handling of a response that carries
#: several tool calls. ``refuse`` is the unchanged default (typed
#: malformed_response); ``report`` returns the sentinel below so a runtime
#: that implements the single-action protocol can acknowledge every id.
MULTIPLE_TOOL_CALLS_REFUSE = "refuse"
MULTIPLE_TOOL_CALLS_REPORT = "report"
MULTIPLE_TOOL_CALLS_MODES = (MULTIPLE_TOOL_CALLS_REFUSE, MULTIPLE_TOOL_CALLS_REPORT)
UNEXECUTED_MULTIPLE_TOOL_CALLS = "__unexecuted_multiple_tool_calls__"


def unexecuted_multiple_tool_calls(raw_tool_calls: Any) -> dict:
    """The internal-shape SENTINEL for an all-unexecuted multi-call response.

    Carries only the raw ids and the selected names -- never the arguments
    (which stay in the immutable source stream's raw response). Structural
    defects in the list are still refused as contract violations.
    """
    if not isinstance(raw_tool_calls, (list, tuple)) or len(raw_tool_calls) < 2:
        raise ToolCallContractViolation(
            "unexecuted_multiple_tool_calls requires a list of at least two calls")
    ids: list[str] = []
    names: list[str] = []
    arguments: list[str] = []
    for call in raw_tool_calls:
        if not isinstance(call, Mapping) or not isinstance(call.get("id"), str):
            raise ToolCallContractViolation(
                "a tool call in a multi-call response has no string id")
        function = call.get("function")
        name = function.get("name") if isinstance(function, Mapping) else None
        args = function.get("arguments") if isinstance(function, Mapping) else None
        ids.append(call["id"])
        names.append(name[:64] if isinstance(name, str) else "")
        # The raw argument STRING is kept verbatim so the runtime can re-enter
        # the assistant message exactly as the provider produced it.
        arguments.append(args if isinstance(args, str) else "{}")
    return {"name": UNEXECUTED_MULTIPLE_TOOL_CALLS,
            "parameters": {"tool_call_ids": ids, "tool_names": names,
                           "tool_arguments": arguments, "count": len(ids)}}


def _is_length_truncated_single_tool_call(raw_tool_calls: Any) -> bool:
    """Exactly one tool call whose ``function.arguments`` string is not valid
    JSON: the shape of a completion cut at the output-token cap inside the
    arguments. Structural defects (no function, no name) are NOT this case."""
    if not isinstance(raw_tool_calls, (list, tuple)) or len(raw_tool_calls) != 1:
        return False
    call = raw_tool_calls[0]
    if not isinstance(call, Mapping):
        return False
    function = call.get("function")
    if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
        return False
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        return False
    try:
        json.loads(arguments)
    except (ValueError, TypeError):
        return True
    return False


def _is_offered_tool_call_with_schema_violation(raw_tool_calls: Any,
                                                offered: Mapping[str, Mapping[str, Any]]) -> bool:
    """Exactly one tool call that names a tool THIS request offered, whose
    ``function.arguments`` is a JSON object, but which violates the offered
    parameter schema (missing required argument / wrong primitive type): the
    shape of a model slip such as ``new_communication_session`` without
    ``target_agent_id``. Structural defects and unoffered tools are NOT this case."""
    if not isinstance(raw_tool_calls, (list, tuple)) or len(raw_tool_calls) != 1:
        return False
    call = raw_tool_calls[0]
    if not isinstance(call, Mapping):
        return False
    function = call.get("function")
    if not isinstance(function, Mapping):
        return False
    name = function.get("name")
    if not isinstance(name, str) or name not in offered:
        return False
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        return False
    try:
        parameters = json.loads(arguments)
    except (ValueError, TypeError):
        return False
    if not isinstance(parameters, Mapping):
        return False
    try:
        _validate_against_offered_schema(name, parameters, offered[name])
    except ToolCallContractViolation:
        return True
    return False


def forbidden_network_transport(payload: Mapping[str, Any]) -> NoReturn:
    """Default transport: the zero-cost stage forbids any network call."""
    raise NetworkForbiddenError(
        "network transport is forbidden in this stage: no API call, no "
        "socket, no HTTP client exists in the scaffold. Tests must inject a "
        "transport double; live activation is a separate user-approved "
        "release (cost approval per .claude/rules/10-cost-and-api-safety.md)")


class OpenAIChatCompletionsProvider(GenerationProvider):
    """Builds chat-completions payloads / parses responses; transport injected.

    ``parameter_observability`` is always ``provider_unobservable``: the API
    does not echo effective sampling parameters and equality is NEVER
    fabricated (MD-F2). Usage is provider-reported; ``model_snapshot`` comes
    from the response's own ``model`` field and is compared per request
    against the profile pin by the base class (audit Section 3 item 1).
    """

    provider_name = "openai"

    def __init__(self, profile: ModelProfile,
                 transport: Transport = forbidden_network_transport,
                 multiple_tool_calls: str = MULTIPLE_TOOL_CALLS_REFUSE) -> None:
        if profile.provider != "openai":
            raise ProviderContractViolation(
                f"profile {profile.profile_id!r} has provider "
                f"{profile.provider!r}; OpenAIChatCompletionsProvider "
                "requires an 'openai' profile — no cross-provider substitution")
        if not profile.model_snapshot:
            raise ProviderContractViolation(
                f"profile {profile.profile_id!r} carries no model_snapshot pin")
        if multiple_tool_calls not in MULTIPLE_TOOL_CALLS_MODES:
            raise ProviderContractViolation(
                f"multiple_tool_calls must be one of {MULTIPLE_TOOL_CALLS_MODES}, "
                f"got {multiple_tool_calls!r}")
        super().__init__(profile, transport)
        # NAME of the env var only. Never read, never logged, never in repr.
        self._credential_env_var_name = profile.credential_env_var_name
        # EVIDENCE_FIRST_DELIBERATION_V2 opt-in (default unchanged: refuse).
        self._multiple_tool_calls = multiple_tool_calls

    # ---- credential surface (name only) --------------------------------
    def credential_env_var_name(self) -> str | None:
        """The env-var NAME a later approved stage would read. Reading the
        variable itself is out of scope for this package by construction:
        no code path here touches the process environment."""
        return self._credential_env_var_name

    def __repr__(self) -> str:  # no key material field exists; none shown
        return (f"{type(self).__name__}("
                f"profile_id={self.profile.profile_id!r}, "
                f"provider='openai', "
                f"model_snapshot={self.profile.model_snapshot!r}, "
                f"endpoint={self.profile.endpoint!r})")

    __str__ = __repr__

    # ---- hooks ----------------------------------------------------------
    def expected_model_snapshot(self) -> str:
        return str(self.profile.model_snapshot)

    def build_payload(self, request: GenerationRequest) -> dict:
        """Chat-completions request body. FULL message list, in upstream
        order — never ``messages[0]`` alone (the audited 8b/9b defect class).
        No logprobs, no hidden state, no auth material."""
        payload: dict[str, Any] = {
            "model": self.expected_model_snapshot(),
            # EVIDENCE_FIRST_DELIBERATION_V2: ``wire_dict`` is exactly
            # {role, content} for a plain message and adds tool_calls /
            # tool_call_id only when the typed message carries them.
            "messages": [m.wire_dict() for m in request.messages],
            "max_tokens": request.requested_max_output_tokens,
            "temperature": request.requested_temperature,
            "stream": False,
        }
        if request.requested_top_p is not None:
            # top_p None means "provider default" (audited matrix semantics):
            # the field is omitted, never fabricated (MD-F2).
            payload["top_p"] = request.requested_top_p
        if request.requested_stop is not None:
            payload["stop"] = list(request.requested_stop)
        if request.tools is not None:
            payload["tools"] = [dict(t) for t in request.tools]
            # R22-5M. GenerationResponse carries exactly ONE tool_call, and
            # the API defaults parallel_tool_calls to true: R22-5L asked for
            # nothing and got 66 calls back across 25 agent_act responses.
            # Pinning it false makes the request agree with the contract the
            # response is parsed into, instead of relying on the parser to
            # discard the surplus. A response that still carries several is
            # refused by parse_result, never truncated.
            payload["parallel_tool_calls"] = False
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        return payload

    def parse_result(self, request: GenerationRequest,
                     raw: Mapping[str, Any],
                     latency_s: float) -> GenerationResponse:
        try:
            model = str(raw["model"])
            choice = raw["choices"][0]
            message = choice["message"]
            finish_reason = str(choice["finish_reason"])
            usage = raw.get("usage") or {}
        except (KeyError, IndexError, TypeError) as exc:
            return make_error_response(
                request_id=request.request_id,
                provider="openai",
                model_snapshot=self.expected_model_snapshot(),
                error_category="malformed_response",
                error_detail=f"unparseable chat-completions body: {exc!r}".encode(),
                latency_s=latency_s)
        # R22-5M. THE ONE conversion from the wire shape to the internal
        # {"name", "parameters"} contract, before the response leaves this
        # module. A refusal here is a typed malformed_response; it is NEVER a
        # KeyError handed to MARBLE, and it is never a silent first-of-many.
        offered_schemas = _offered_tool_parameter_schemas(request)
        try:
            raw_calls = message.get("tool_calls")
            if (self._multiple_tool_calls == MULTIPLE_TOOL_CALLS_REPORT
                    and isinstance(raw_calls, (list, tuple)) and len(raw_calls) > 1):
                # EVIDENCE_FIRST_DELIBERATION_V2 (spec section 7): NOTHING is
                # executed, nothing is truncated to the first call, and the
                # raw call ids/names are preserved so the runtime can answer
                # EVERY id with an explicit not-executed tool response and
                # retry once. The response stays ``ok``; the sentinel name is
                # not an offered tool, so a legacy consumer denies it.
                tool_call = unexecuted_multiple_tool_calls(raw_calls)
            else:
                tool_call = normalize_openai_tool_calls(raw_calls, offered_schemas)
        except ToolCallContractViolation as exc:
            if (self._multiple_tool_calls == MULTIPLE_TOOL_CALLS_REPORT
                    and finish_reason == _LENGTH_CUTOFF_FINISH_REASON
                    and _is_length_truncated_single_tool_call(raw_calls)):
                # EVIDENCE_FIRST_DELIBERATION_V2 (report mode only): the
                # provider cut the completion at the output-token cap in the
                # middle of ONE tool call's JSON arguments. The call cannot
                # be executed; it is passed through as "no tool call" with
                # finish_reason=length so the runtime's bounded protocol
                # retry (spec section 7) tells the model to act again,
                # instead of a hard BLOCK of the whole episode. The raw
                # response stays in the immutable source stream. Never a
                # silent repair: the runtime records the protocol retry.
                tool_call = None
            elif (self._multiple_tool_calls == MULTIPLE_TOOL_CALLS_REPORT
                    and _is_offered_tool_call_with_schema_violation(raw_calls, offered_schemas)):
                # EVIDENCE_FIRST_DELIBERATION_V2 (report mode only; live
                # amendment 2026-09-09, EV2R-DESC1 unit 1 request efd-v2-000324):
                # the model called ONE offered tool but omitted a required
                # argument (new_communication_session without target_agent_id)
                # or gave the wrong primitive type. Nothing is executed and
                # nothing is repaired: the call is passed through as "no tool
                # call" so the runtime's bounded protocol retry (spec section 7)
                # tells the model to act again, instead of a hard BLOCK of the
                # whole episode. The raw response stays in the source stream;
                # the binding flags it as dropped_invalid_tool_call.
                tool_call = None
            else:
                return make_error_response(
                    request_id=request.request_id,
                    provider="openai",
                    model_snapshot=self.expected_model_snapshot(),
                    error_category="malformed_response",
                    error_detail=f"tool call rejected at the provider boundary: "
                                 f"{exc}".encode(),
                    latency_s=latency_s)
        return GenerationResponse(
            request_id=request.request_id,
            provider="openai",
            model_snapshot=model,
            provider_request_id=(str(raw["id"]) if raw.get("id") is not None
                                 else None),
            text=str(message.get("content") or ""),
            tool_call=tool_call,
            effective_max_output_tokens=None,
            effective_temperature=None,
            effective_top_p=None,
            parameter_observability="provider_unobservable",
            top_p_normalized=False,
            top_p_normalization_basis=None,
            parameter_mismatch=False,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            usage_source="provider_reported",
            latency_s=latency_s,
            finish_reason=finish_reason,
            # Basis: the provider's own finish_reason length signal — the
            # ONLY cap evidence an API exposes; never inferred silently.
            cap_reached=(finish_reason == _LENGTH_CUTOFF_FINISH_REASON),
            finish_status="ok",
            error_category=None,
            error_detail_sha256=None,
            retry_count=0,
            fallback_used=False,
            local_extensions={},
        )
