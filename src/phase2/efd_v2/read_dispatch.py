"""Actor-aware read dispatcher for EVIDENCE_FIRST_DELIBERATION_V2.

This is the narrow entry point the local audit (section 3.3) says V2 must
provide: an actor-bound read that REUSES the real authorization boundary
instead of enabling the generic upstream ``query_db`` action.

For every read the dispatcher:

1. maps the actor id to its role and resolves the projection named by the
   tool (``read_<projection>``);
2. enforces the EXISTING evidence-channel ACL (``scripts/phase2/tool_acl.py``
   ``enforce``: block + log, never redirect) for that arm/role/projection --
   under RC11 an actor can only read the projections of its own channel;
3. executes the FIXED, scrubbed, column-allowlisted projection through the
   existing identity-recording observer backend (``task_db.IdentityRecordingBackend``
   over ``evidence_channels.RealToolBackend``) bound to the dedicated
   observer role, so the instrument never writes into what it measures;
4. returns a typed result with ``status`` in {observed, observed_empty,
   error, denied}, the parsed columns/rows, ``row_count``, ``collected_at``
   (the time the query returned -- NOT the incident time),
   ``measurement_window`` (None: the projections are cumulative counters or
   instantaneous views; no window is known) and ``snapshot_id`` (None: no
   shared same-instant snapshot is guaranteed across actors; spec section 10).

The tool a model is OFFERED is exactly the set the ACL authorizes for that
actor, so route selection never exposes another channel's data.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

import tool_acl as ACL
from actor_evidence import CHANNEL_ORDER, CHANNEL_TOOL_ORDER, TOOL_SIGNAL_SOURCE
from evidence_channels import TOOL_CHANNEL

from efd_v2.tool_gate_v2 import projection_of, read_tool_name

_CHANNEL_DESCRIPTION = {
    "INSERT_CHANNEL": "INSERT-related statement statistics (cumulative counters)",
    "LOCK_CHANNEL": "current lock/activity picture (instantaneous view)",
    "VACUUM_CHANNEL": "table, dead-tuple, vacuum-progress and vacuum-statement statistics",
    "REDUNDANT_INDEX_CHANNEL": "index definitions and index usage statistics",
    "FETCH_CHANNEL": "SELECT-related statement statistics (cumulative counters)",
}


class ReadDispatchError(RuntimeError):
    """Fail-closed dispatcher construction error."""


def parse_projection_text(text: str) -> tuple[list[str], list[list[str]]]:
    """Parse the backend's ``col | col\\nv | v`` rendering into columns/rows.
    Empty text or a header-only text yields zero rows."""
    lines = [ln for ln in (text or "").splitlines()]
    if not lines:
        return [], []
    columns = [c.strip() for c in lines[0].split(" | ")]
    rows = [[c for c in ln.split(" | ")] for ln in lines[1:] if ln.strip() != ""]
    return columns, rows


class ActorAwareReadDispatcher:
    """``tools_for(agent_id)`` / ``execute(agent_id, tool_name, arguments)``."""

    def __init__(self, *, arm: str, role_of_agent: Mapping[str, str],
                 acl_cfg: Mapping[str, Any], backend: Any, run_id: str,
                 acl_log: list | None = None,
                 require_observer_silence: bool = True,
                 clock: Callable[[], datetime] | None = None) -> None:
        if backend is None:
            raise ReadDispatchError("a read backend is required")
        self.arm = str(arm)
        self.role_of_agent = dict(role_of_agent)
        self.acl_cfg = acl_cfg
        self.backend = backend
        self.run_id = str(run_id)
        self.acl_log = acl_log if acl_log is not None else []
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.observations: list[dict[str, Any]] = []
        self._seq = 0
        silence = getattr(backend, "silence_observer", None)
        self.observer_silenced = bool(silence()) if callable(silence) else False
        if require_observer_silence and not self.observer_silenced:
            raise ReadDispatchError(
                "observer statement tracking could not be silenced for the read "
                "backend; refusing to serve reads that would record their own "
                "statements into the projections they read (fail-closed, same "
                "rule as the P3 snapshot acquisition)")

    # -- offers ------------------------------------------------------------
    def authorized_projections(self, agent_id: str) -> list[tuple[str, str]]:
        role = self.role_of_agent.get(agent_id)
        if role is None:
            return []
        allowed = ACL.authorized_channels(self.arm, role, self.acl_cfg)
        out: list[tuple[str, str]] = []
        for channel in CHANNEL_ORDER:
            if channel not in allowed:
                continue
            for tool in CHANNEL_TOOL_ORDER[channel]:
                out.append((channel, tool))
        return out

    def tools_for(self, agent_id: str) -> list[dict[str, Any]]:
        """The read tools THIS actor may call: exactly its authorized
        projections, as OpenAI function schemas with no free parameters."""
        tools: list[dict[str, Any]] = []
        for channel, projection in self.authorized_projections(agent_id):
            source = TOOL_SIGNAL_SOURCE.get(projection, "live_view")
            desc = (f"Read your authorized projection '{projection}' of "
                    f"{channel}: {_CHANNEL_DESCRIPTION.get(channel, channel)}. "
                    f"Signal source: {source}. The fixed query is executed for "
                    "you and its actual rows are returned; the collection time "
                    "is when the query returned, not when the incident started.")
            tools.append({"type": "function", "function": {
                "name": read_tool_name(projection),
                "description": desc,
                "parameters": {"type": "object", "properties": {},
                               "required": [], "additionalProperties": False}}})
        return tools

    # -- execution ---------------------------------------------------------
    def _observation_id(self, agent_id: str, projection: str, collected_at: str) -> str:
        self._seq += 1
        raw = f"{self.run_id}|obs|{agent_id}|{projection}|{self._seq}|{collected_at}"
        return "obs-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def execute(self, agent_id: str, tool_name: str,
                arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        collected_at = self._clock().isoformat()
        projection = projection_of(tool_name)
        role = self.role_of_agent.get(agent_id)
        base = {"tool": projection or tool_name, "channel": TOOL_CHANNEL.get(projection or ""),
                "collected_at": collected_at, "measurement_window": None,
                "snapshot_id": None, "columns": [], "rows": [], "row_count": None,
                "text": "", "actor_id": agent_id, "role": role, "arm": self.arm}
        if projection is None or role is None or projection not in TOOL_CHANNEL:
            result = dict(base, status="denied",
                          explanation=f"{tool_name!r} is not an authorized read tool "
                                      f"for {agent_id}")
            self._record(result)
            return result
        try:
            ACL.enforce(self.arm, role, projection, self.acl_cfg, self.acl_log)
        except ACL.ACLViolation as exc:
            # Blocked and logged by the EXISTING ACL; never redirected.
            result = dict(base, status="denied",
                          explanation=f"access denied by the evidence-channel ACL: {exc}")
            self._record(result)
            return result
        try:
            text = self.backend.observe(projection)
        except Exception as exc:  # noqa: BLE001 - reported as a failed read
            result = dict(base, status="error",
                          explanation=f"{type(exc).__name__}: {str(exc)[:400]}")
            self._record(result)
            return result
        columns, rows = parse_projection_text(text)
        status = "observed" if rows else "observed_empty"
        result = dict(base, status=status, columns=columns, rows=rows,
                      row_count=len(rows), text=text,
                      signal_source=TOOL_SIGNAL_SOURCE.get(projection, "live_view"),
                      explanation=("query executed; no data rows were returned"
                                   if not rows else "query executed"))
        result["observation_id"] = self._observation_id(agent_id, projection, collected_at)
        self._record(result)
        return result

    def _record(self, result: dict[str, Any]) -> None:
        row = {k: v for k, v in result.items() if k not in ("rows", "columns")}
        row["text_sha256"] = hashlib.sha256(
            str(result.get("text", "")).encode("utf-8")).hexdigest()
        row["chars"] = len(str(result.get("text", "")))
        self.observations.append(row)

    def audit(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        for o in self.observations:
            by_status[o["status"]] = by_status.get(o["status"], 0) + 1
        return {
            "schema": "efd-v2-read-dispatch-audit-v1",
            "arm": self.arm, "run_id": self.run_id,
            "observer_silenced": self.observer_silenced,
            "n_reads": len(self.observations),
            "reads_by_status": by_status,
            "acl_decisions": len(self.acl_log),
            "acl_denied": sum(1 for r in self.acl_log if not r.get("allowed")),
            "observations": list(self.observations),
        }


def role_tools_summary(dispatcher: ActorAwareReadDispatcher,
                       agent_ids: Sequence[str]) -> dict[str, list[str]]:
    return {a: [t["function"]["name"] for t in dispatcher.tools_for(a)]
            for a in agent_ids}
