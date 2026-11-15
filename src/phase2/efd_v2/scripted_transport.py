"""Scripted transport double for the EFD V2 DRY RUN.

Replaces ONLY the HTTPS dispatcher: the real provider builds the real payload
from the full typed message list, the real governed/recording transport
wrappers reserve budget and record request+response, and the real parser /
tool-call normalization runs on what comes back. This double reads the
payload (offered tools, message texts) and answers with an OpenAI-shaped
chat-completion JSON that drives every V2 protocol branch: warmup read, note,
contact/skip, in-session read then reply then explicit end, refresh, planner
finalization and continue/stop.

Its text is synthetic and is labelled so in every artifact; a dry run is
engineering evidence for the control flow, never a collaboration result.
Usage tokens are an estimate (utf-8 bytes / 4) so the dry run yields a cost
projection; the live provider's own usage replaces it.
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping

_SESSION_RE = re.compile(r"Current conversation \(session ([0-9a-f]{8})\)")
_ALLOWED_RE = re.compile(r"ALLOWED_CAUSES: (\[[^\]]*\])")
_OBS_RE = re.compile(r"\[(obs-[0-9a-f]{16})\]")


def _tool_names(payload: Mapping[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in (payload.get("tools") or [])]


def _user_text(payload: Mapping[str, Any]) -> str:
    """All prompt text the model would read (the planner's decide prompt is
    a ``system`` message upstream, the summarize prompt a ``user`` one)."""
    texts = [m.get("content") or "" for m in payload.get("messages", [])
             if m.get("role") in ("user", "system")]
    return "\n".join(texts)


def _bytes(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


class ScriptedEfdTransport:
    """``payload -> raw chat-completion mapping``; no network, no credential."""

    def __init__(self, model_snapshot: str, *, stop_after_round: int = 1) -> None:
        self.model_snapshot = model_snapshot
        self.stop_after_round = stop_after_round
        self.calls = 0
        self.decide_calls = 0
        self.session_turns: dict[str, int] = {}
        self.contact_calls = 0
        self.read_calls = 0

    # -- helpers -------------------------------------------------------------
    def _wrap(self, payload: Mapping[str, Any], *, text: str | None = None,
              tool_call: tuple[str, dict] | None = None) -> dict:
        self.calls += 1
        message: dict[str, Any] = {"role": "assistant", "content": text}
        finish = "stop"
        if tool_call is not None:
            name, args = tool_call
            message["content"] = None
            message["tool_calls"] = [{
                "id": f"call_scripted_{self.calls:05d}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}]
            finish = "tool_calls"
        prompt_tokens = max(1, _bytes(payload.get("messages")) // 4
                            + _bytes(payload.get("tools") or []) // 4)
        completion_tokens = max(1, _bytes(message) // 4)
        return {
            "id": f"chatcmpl-scripted-{self.calls:05d}",
            "object": "chat.completion",
            "model": self.model_snapshot,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
            "scripted": True,
        }

    # -- dispatch --------------------------------------------------------------
    def __call__(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        names = _tool_names(payload)
        user = _user_text(payload)
        reads = [n for n in names if n.startswith("read_")]
        if names:
            if "communicate_to" in names:
                return self._session(payload, names, user, reads)
            if "new_communication_session" in names:
                return self._contact(payload, names, user)
            if reads:
                self.read_calls += 1
                if "skip_read" in names and self.read_calls % 2 == 0:
                    return self._wrap(payload, tool_call=("skip_read", {}))
                return self._wrap(payload, tool_call=(reads[0], {}))
            return self._wrap(payload, tool_call=(names[0], {}))
        # untooled calls
        if user.startswith("Summarize the output of the agents"):
            allowed = _ALLOWED_RE.search(user)
            labels = json.loads(allowed.group(1)) if allowed else ["A", "B"]
            picked = labels[:2] if len(labels) >= 2 else labels
            text = ("[SCRIPTED DRY-RUN TEXT] Synthesis of the actor reports.\n"
                    f"<FINAL>{json.dumps({'ranked_causes': picked})}</FINAL>")
            return self._wrap(payload, text=text)
        if "single key 'continue'" in user:
            self.decide_calls += 1
            cont = self.decide_calls < self.stop_after_round
            return self._wrap(payload, text=json.dumps({"continue": cont}))
        if "working note" in user or "Update your current working note" in user:
            obs = _OBS_RE.findall(user)
            text = ("[SCRIPTED DRY-RUN TEXT] Working note. Verified so far: "
                    + (", ".join(sorted(set(obs))[:3]) if obs else "one own read")
                    + ". Not yet verified: causes outside my channel.")
            return self._wrap(payload, text=text)
        return self._wrap(payload, text="[SCRIPTED DRY-RUN TEXT] ok")

    def _contact(self, payload, names, user):
        self.contact_calls += 1
        tool = next(t for t in payload["tools"]
                    if t["function"]["name"] == "new_communication_session")
        enum = tool["function"]["parameters"]["properties"]["target_agent_id"]["enum"]
        if self.contact_calls % 2 == 1 and enum:
            obs = _OBS_RE.findall(user)
            msg = ("[SCRIPTED DRY-RUN TEXT] I read my own channel "
                   f"({obs[0] if obs else 'no observation id'}); what does your "
                   "channel show for the same period?")
            return self._wrap(payload, tool_call=(
                "new_communication_session", {"target_agent_id": enum[0], "message": msg}))
        return self._wrap(payload, tool_call=("skip_contact", {}))

    def _session(self, payload, names, user, reads):
        m = _SESSION_RE.search(user)
        sid = m.group(1) if m else "nosession"
        turn = self.session_turns.get(sid, 0) + 1
        self.session_turns[sid] = turn
        latest = ""
        lm = re.search(r"Latest message from (\w+): (.*)", user)
        if lm:
            latest = lm.group(2)[:80]
        if turn == 1 and reads:
            return self._wrap(payload, tool_call=(reads[0], {}))
        if turn <= 3:
            text = (f"[SCRIPTED DRY-RUN TEXT] Replying to what you sent (\"{latest}\"): "
                    "my own read returned rows; here is my reading of them.")
            return self._wrap(payload, tool_call=("communicate_to", {"message": text}))
        return self._wrap(payload, tool_call=(
            "end_session", {"final_message": "[SCRIPTED DRY-RUN TEXT] Thanks, ending here."}))
