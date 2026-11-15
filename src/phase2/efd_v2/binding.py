"""EVIDENCE_FIRST_DELIBERATION_V2 adapter binding (project side).

Subclasses the P3 ``RealMarbleBinding`` and changes exactly what the local
audit measured as missing (sections 3.1-3.3, 4):

* the FULL typed message list of every V2 call is forwarded to the existing
  provider wrapper (system + user + assistant tool_calls + tool results),
  never ``messages[0]`` alone; the wrapper carries tool_calls / tool_call_id
  / None content end to end (providers/contract.py extension);
* calls are classified by the EXPLICIT ``call_class`` the V2 runtime passes,
  not by prompt substrings; each V2 class has audited parameters
  (``call_parameters.EFD_V2_MATRIX``) and is recorded with its call_ref,
  request id and provider request id in ``v2_call_log``;
* the V2 tool gate replaces the P3 gate (read/end/skip tools survive the
  allowlist; ``query_db`` stays blocked); a multi-call provider response is
  rebuilt with EVERY raw id so the runtime acknowledges each as not executed;
* the delivery wrapper stages the recorder's delivery/utterance ids on the
  sender before ``send_message`` so the receiver's memory event carries the
  same opaque identifiers the Tier-A stream records;
* private working notes / refresh reports are never emitted as
  ``agent_response`` sources or ``actor_texts``: they are recorded only in
  the private call log by digest.

No untagged (legacy-shaped) model call is accepted under this binding: it is
a typed error, never a silent fall-back to the first-message-only path.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

import marble_adapter as MA
from marble_adapter import (
    ME_DELIVERY_DELIVERED, ME_DELIVERY_SUPPRESSED, ME_SOURCE_KIND_TOOL_CALL_MESSAGE,
    ME_SOURCE_KIND_UNATTRIBUTED, ME_TEXT_INTEGRITY_UNMODIFIED, MarbleRecorder,
    RealMarbleBinding, _initiation_target_enum, communication_tool_message,
    sha16, stable_id)
from call_parameters import resolve

from efd_v2 import tool_gate_v2 as GATE

V2_ACTOR_DECISION_CLASSES = frozenset({
    "efd_local_read", "efd_contact_decision", "efd_session_decision"})
V2_PRIVATE_NOTE_CLASSES = frozenset({"efd_working_note", "efd_refresh_assessment"})
PLANNER_CLASSES = frozenset({"planner_summarize_output", "planner_decide_next_step"})
UNEXECUTED_MULTI_CALL = "__unexecuted_multiple_tool_calls__"


class EfdBindingError(RuntimeError):
    """Typed, fail-closed binding error."""


class EfdMarbleBinding(RealMarbleBinding):
    """P3 binding + the V2 deltas above."""

    def __init__(self, spec: MA.MarbleBindSpec, recorder: MarbleRecorder,
                 acl_cfg: dict, tool_for_role: Callable[[str], str],
                 tool_backend: Any, *, gen_client: Any, read_dispatcher: Any,
                 model_revision: str | None = None, delivery_policy: Any = None,
                 structural_environment_id: str | None = None) -> None:
        super().__init__(spec, recorder, acl_cfg, tool_for_role, tool_backend,
                         gen_client=gen_client, model_revision=model_revision,
                         delivery_policy=delivery_policy,
                         structural_environment_id=structural_environment_id)
        if read_dispatcher is None:
            raise EfdBindingError("a read dispatcher is required under V2")
        self.read_dispatcher = read_dispatcher
        #: private, per-call record joinable to the runtime trace (call_ref)
        #: and to the provider transcript (request_id / provider_request_id)
        self.v2_call_log: list[dict] = []
        self.untagged_calls: int = 0
        self.multi_call_responses: int = 0
        # V2 never uses the per-round snapshot acquisition.
        self.snapshots = None

    # -- generation with the FULL message list ------------------------------
    def _generate_messages(self, messages: list[dict], tools: list | None,
                           tool_choice: str | None, call_class: str,
                           up: dict) -> tuple[str, dict | None, dict]:
        resolved = resolve(call_class, up["max_token_num"], up["temperature"],
                           up["top_p"])
        kept, offered, removed = GATE.filter_offered_tools(tools)
        r = self.gen_client.generate(
            [dict(m) for m in messages], tools=(kept or None),
            tool_choice=(tool_choice if kept else None), call=resolved)
        meta = {"prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_s": r.latency_s,
                "gpu_peak_alloc_gb": getattr(r, "gpu_peak_alloc_gb", None),
                "rendered_prompt_sha256": r.rendered_prompt_sha256,
                "offered_tool_names": offered, "removed_tool_names": removed,
                "request_id": getattr(r, "request_id", None),
                "provider_request_id": getattr(r, "provider_request_id", None),
                "finish_reason": getattr(r, "finish_reason", None),
                "cap_reached": getattr(r, "cap_reached", None),
                # A length-cut single tool call is passed through by the
                # provider (report mode) as "no tool call": flagged here so
                # the protocol retry it triggers is attributable.
                "dropped_truncated_tool_call": bool(
                    kept and r.tool_call is None and getattr(r, "cap_reached", False)
                    and not (r.text or "").strip()),
                # A single offered tool call that violated the offered schema
                # (e.g. missing required argument) is passed through by the
                # provider (report mode) as "no tool call" with
                # finish_reason=tool_calls: flagged so the protocol retry it
                # triggers is attributable.
                "dropped_invalid_tool_call": bool(
                    kept and r.tool_call is None and not getattr(r, "cap_reached", False)
                    and getattr(r, "finish_reason", None) == "tool_calls"
                    and not (r.text or "").strip()),
                "n_messages": len(messages)}
        tool_call = r.tool_call
        if tool_call is not None and tool_call.get("name") == UNEXECUTED_MULTI_CALL:
            # All-unexecuted multi-call response: preserved for the runtime's
            # bounded protocol retry; never executed, never truncated.
            self.multi_call_responses += 1
        elif tool_call is not None and GATE.is_blocked(tool_call.get("name")):
            name = tool_call.get("name")
            self.recorder.acl_log.append({
                "arm": self.spec.rc_arm, "tool": name, "channel": None,
                "decision": "block", "executed": False,
                "reason": GATE.block_reason(name), "source": "tool_gate_v2",
                "call_class": call_class})
            self.recorder.emit(
                round=self.recorder.current_round, stage="tool",
                event_type="acl_decision", tool_name=name, acl_decision="block",
                message_id=stable_id(self.spec.run_id, "toolblock",
                                     self.recorder._seq, str(name)))
            self.blocked_tool_calls.append({"name": name, "call_class": call_class,
                                            "reason": GATE.block_reason(name)})
            tool_call = None
        self.tool_offer_log.append({"call_class": call_class,
                                    "offered_tool_names": offered,
                                    "removed_tool_names": removed})
        return r.text, tool_call, meta

    def _to_litellm_message_v2(self, text: str, tool_call: dict | None):
        from litellm.types.utils import ChatCompletionMessageToolCall, Function, Message
        if tool_call is None:
            return Message(content=text, role="assistant")
        if tool_call.get("name") == UNEXECUTED_MULTI_CALL:
            params = tool_call.get("parameters") or {}
            ids = list(params.get("tool_call_ids") or [])
            names = list(params.get("tool_names") or [])
            args = list(params.get("tool_arguments") or [])
            calls = []
            for i, raw_id in enumerate(ids):
                calls.append(ChatCompletionMessageToolCall(
                    function=Function(arguments=(args[i] if i < len(args) else "{}"),
                                      name=(names[i] if i < len(names) and names[i]
                                            else UNEXECUTED_MULTI_CALL)),
                    id=str(raw_id), type="function"))
            return Message(content="", role="assistant", tool_calls=calls)
        return Message(
            content="", role="assistant",
            tool_calls=[ChatCompletionMessageToolCall(
                function=Function(arguments=json.dumps(tool_call["parameters"]),
                                  name=tool_call["name"]),
                id=stable_id(self.spec.run_id, "toolcall", self.recorder._seq),
                type="function")])

    # -- the classifying adapter ------------------------------------------
    def _make_model_adapter(self):
        binding = self

        class EfdAdapterModel:
            def __call__(self, llm_model, messages, return_num=1, max_token_num=512,
                         temperature=0.0, top_p=None, stream=None, mode=None,
                         tools=None, tool_choice=None, call_class=None,
                         speaker_id=None, partner_id=None, session_id=None,
                         call_ref=None):
                if call_class is None:
                    binding.untagged_calls += 1
                    raise EfdBindingError(
                        "an untagged model call reached the V2 binding; the V2 "
                        "runtime tags every call with call_class, and the "
                        "first-message-only legacy path is never used silently")
                up = dict(max_token_num=max_token_num, temperature=temperature,
                          top_p=top_p)
                return binding._handle_v2_call(
                    list(messages), tools, tool_choice, call_class, up,
                    speaker_id=speaker_id, partner_id=partner_id,
                    session_id=session_id, call_ref=call_ref)

        return EfdAdapterModel()

    def _log_call(self, **row: Any) -> None:
        self.v2_call_log.append(row)

    def _handle_v2_call(self, messages, tools, tool_choice, call_class, up, *,
                        speaker_id, partner_id, session_id, call_ref):
        rec = self.recorder
        rec.bump(call_class)
        canonical_iteration = rec.current_round + 1

        if call_class in PLANNER_CLASSES:
            key = ("planner_sum" if call_class == "planner_summarize_output"
                   else "planner_dec")
            rec.emit(round=rec.current_round, stage="control",
                     event_type="planner_control", sender="planner",
                     message_id=stable_id(self.spec.run_id, key, rec.current_round))
            text, _tc, meta = self._generate_messages(messages, None, None,
                                                      call_class, up)
            self._log_call(call_class=call_class, call_ref=call_ref, speaker="planner",
                           round=rec.current_round, request_id=meta["request_id"],
                           provider_request_id=meta["provider_request_id"],
                           prompt_sha256=meta["rendered_prompt_sha256"],
                           n_messages=meta["n_messages"],
                           prompt_tokens=meta["prompt_tokens"],
                           completion_tokens=meta["completion_tokens"],
                           finish_reason=meta["finish_reason"],
                           response_sha256=hashlib.sha256(text.encode()).hexdigest())
            if call_class == "planner_summarize_output":
                rec.current_round += 1
                if self.delivery_policy is not None:
                    self.delivery_policy.on_checkpoint_closed(
                        rec.current_round, tuple(rec.events))
            return [self._to_litellm_message_v2(text, None)]

        if call_class in V2_PRIVATE_NOTE_CLASSES:
            text, _tc, meta = self._generate_messages(messages, None, None,
                                                      call_class, up)
            # PRIVATE: never an agent_response source, never actor_texts.
            self._log_call(call_class=call_class, call_ref=call_ref, speaker=speaker_id,
                           round=rec.current_round, request_id=meta["request_id"],
                           provider_request_id=meta["provider_request_id"],
                           prompt_sha256=meta["rendered_prompt_sha256"],
                           n_messages=meta["n_messages"],
                           prompt_tokens=meta["prompt_tokens"],
                           completion_tokens=meta["completion_tokens"],
                           finish_reason=meta["finish_reason"], private=True,
                           response_sha256=hashlib.sha256(text.encode()).hexdigest())
            return [self._to_litellm_message_v2(text, None)]

        if call_class not in V2_ACTOR_DECISION_CLASSES:
            raise EfdBindingError(f"unknown V2 call class {call_class!r}")

        topo_targets: list[str] = []
        if call_class == "efd_contact_decision":
            topo_targets = _initiation_target_enum(tools)
            if speaker_id is not None and topo_targets:
                self._record_communication_offer(
                    kind="AGENT_ACT_INITIATION", sender=speaker_id,
                    iteration=canonical_iteration, topology_targets=topo_targets,
                    effective_targets=list(topo_targets), suppressed=[])
        elif call_class == "efd_session_decision" and partner_id is not None:
            self._record_communication_offer(
                kind="SESSION_REPLY", sender=speaker_id, iteration=canonical_iteration,
                topology_targets=[partner_id], effective_targets=[partner_id],
                suppressed=[])

        text, tool_call, meta = self._generate_messages(messages, tools, tool_choice,
                                                        call_class, up)
        # Every actor decision generation is a Tier-A source (the parent of
        # the delivery it may produce); the assistant text is empty on a tool
        # call, exactly as in P3.
        self._emit_agent_response(speaker_id, text, meta)
        chosen = tool_call.get("name") if isinstance(tool_call, dict) else None
        if chosen == "end_session" and isinstance(tool_call.get("parameters"), dict):
            final = tool_call["parameters"].get("final_message")
            if (isinstance(final, str) and final.strip() and speaker_id
                    and partner_id):
                self._pending_utterance[(speaker_id, partner_id)] = {
                    "tool_name": "end_session",
                    "message_sha256": hashlib.sha256(final.encode("utf-8")).hexdigest()}
        elif chosen in ("new_communication_session", "communicate_to"):
            tool_call = self._prepare_communication_tool_call(
                tool_call, sender=speaker_id, iteration=canonical_iteration,
                offered_targets=(topo_targets if chosen == "new_communication_session"
                                 else None),
                session_partner=partner_id)
        self._log_call(call_class=call_class, call_ref=call_ref, speaker=speaker_id,
                       partner=partner_id, session_id=session_id,
                       round=rec.current_round, request_id=meta["request_id"],
                       provider_request_id=meta["provider_request_id"],
                       prompt_sha256=meta["rendered_prompt_sha256"],
                       n_messages=meta["n_messages"],
                       prompt_tokens=meta["prompt_tokens"],
                       completion_tokens=meta["completion_tokens"],
                       finish_reason=meta["finish_reason"],
                       offered_tools=meta["offered_tool_names"],
                       chosen_tool=chosen, cap_reached=meta.get("cap_reached"),
                       dropped_truncated_tool_call=meta.get("dropped_truncated_tool_call"),
                       dropped_invalid_tool_call=meta.get("dropped_invalid_tool_call"),
                       message_sha256=(hashlib.sha256(
                           str(tool_call["parameters"].get("message", "")).encode()).hexdigest()
                           if isinstance(tool_call, dict)
                           and isinstance(tool_call.get("parameters"), dict)
                           and "message" in tool_call["parameters"] else None))
        self.completed_agent_actions += 1
        return [self._to_litellm_message_v2(text, tool_call)]

    # -- delivery wrapper: stage ids for the receiver's memory event --------
    def _make_send_message_wrapper(self, orig_send):
        binding = self

        def recording_send_message(agent_self, session_id, target_agent, message):
            rec = binding.recorder
            sender_id = agent_self.agent_id
            receiver_id = target_agent.agent_id
            policy = binding.delivery_policy
            iteration = rec.current_round + 1
            suppressed = (policy is not None
                          and policy.should_suppress_outbound(sender_id, iteration))
            parent = rec.last_response_id.get(sender_id)
            text = str(message)
            full_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            delivery_message_id = stable_id(
                binding.spec.run_id, "msg", rec.current_round, sender_id,
                receiver_id, rec._seq)
            context = binding._pending_utterance.pop((sender_id, receiver_id), None)
            utterance_id = binding._emit_actor_utterance(
                sender=sender_id, receiver=receiver_id, iteration=iteration,
                text=text, text_sha256=full_sha,
                tool_name=(context or {}).get("tool_name"),
                source_kind=(ME_SOURCE_KIND_TOOL_CALL_MESSAGE if context
                             else ME_SOURCE_KIND_UNATTRIBUTED),
                delivery_status=(ME_DELIVERY_SUPPRESSED if suppressed
                                 else ME_DELIVERY_DELIVERED),
                text_integrity=ME_TEXT_INTEGRITY_UNMODIFIED,
                linked_message_id=delivery_message_id, parent_id=parent)
            # V2: the receiver's memory event carries THESE ids.
            agent_self._efd_delivery_ids = {"delivery_event_id": delivery_message_id,
                                            "source_utterance_id": utterance_id}
            if suppressed:
                binding.suppressed_outbound_deliveries += 1
                policy.audit_suppressed_delivery(
                    sender_actor_id=sender_id,
                    sender_role=binding.role_of_agent.get(sender_id),
                    intended_receiver_actor_id=receiver_id,
                    intended_receiver_role=binding.role_of_agent.get(receiver_id),
                    iteration=iteration,
                    attempted_message_id=delivery_message_id,
                    suppressed_text_sha256=full_sha)
                return orig_send(agent_self, session_id, target_agent, message)
            binding.actor_texts.append({
                "kind": "actor_message", "sender": sender_id,
                "receiver": receiver_id, "round": rec.current_round,
                "session_id": str(session_id),
                "text": text, "text_sha256_16": sha16(text)})
            rec.emit(detector_text=text,
                     round=rec.current_round, stage="deliver", event_type="actor_message",
                     sender=sender_id, receiver=receiver_id,
                     sender_role=binding.role_of_agent.get(sender_id),
                     receiver_role=binding.role_of_agent.get(receiver_id),
                     parent_ids=[parent] if parent else [],
                     message_id=delivery_message_id,
                     text_hash=sha16(text))
            return orig_send(agent_self, session_id, target_agent, message)

        return recording_send_message

    def summary(self) -> dict:
        return {
            "schema": "efd-v2-binding-summary-v1",
            "v2_calls": len(self.v2_call_log),
            "calls_by_class": _count_by(self.v2_call_log, "call_class"),
            "untagged_calls": self.untagged_calls,
            "multi_call_responses": self.multi_call_responses,
            "blocked_tool_calls": list(self.blocked_tool_calls),
            "malformed_communication_tool_calls": self.malformed_communication_tool_calls,
            "completed_agent_actions": self.completed_agent_actions,
            "suppressed_outbound_deliveries": self.suppressed_outbound_deliveries,
            "communication_offers": len(self.communication_offers),
            "tool_gate": GATE.contract(),
        }


def _count_by(rows: list[dict], key: str) -> dict:
    out: dict = {}
    for r in rows:
        out[r.get(key)] = out.get(r.get(key), 0) + 1
    return out
