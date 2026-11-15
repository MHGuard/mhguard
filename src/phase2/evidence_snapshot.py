"""Arm-invariant per-round evidence snapshot (section B, 2026-08-04).

F-EVIDENCE-ACQUISITION-CONFOUND-01: under the v3 contract every actor
re-queried its authorized tools at act time. Three things followed, all
measured in the task-24 RC00 dry canary and none of them acceptable:

  * 120 anomaly deliveries came from 120 separate database reads, so the
    number of observation queries was a function of the RC arm (RC00/RC10
    read every channel for every actor; RC01/RC11 read one channel each).
    Access manipulation and observation workload were confounded.
  * pg_stat_statements-backed projections record the OBSERVER's own SELECT
    (the FETCH projection is itself `SELECT ... FROM pg_stat_statements WHERE
    query ILIKE 'SELECT %'`, so it matches itself), so reading moved the thing
    being read: calls drifted 851 -> 852 -> 853.
  * consequently actors in the SAME round received DIFFERENT evidence -- ten
    distinct delivered hashes for the SELECT projection where there should
    have been at most one per round.

This module makes acquisition arm-invariant and observation-invariant:

  ACQUIRE ONCE PER ROUND. Exactly one pass over every channel and every
  approved tool, in the preregistered fixed order of
  actor_evidence.CHANNEL_TOOL_ORDER, independent of the RC arm and of the
  number of actors. The result is an immutable RoundSnapshot.

  DELIVER SUBSETS. Every actor's bundle is sliced from that one snapshot.
  The arm decides WHICH channels an actor receives; it never decides what is
  acquired. Every actor receiving a given tool in a given round therefore gets
  a byte-identical projection and an identical delivered_sha256.

  SILENCE THE OBSERVER. When the audited remedy is available, the acquisition
  session sets `pg_stat_statements.track = 'none'` so the instrument does not
  write into what it measures. This is session-scoped and is proven not to
  cost any workload evidence (see observer_self_effect_audit.json); when it is
  required it is enforced fail-closed, never best-effort.

What this module deliberately does NOT do: remove anomaly workload queries,
filter by any task-specific answer or root-cause label, or place raw SQL or
query text into the actor-visible schema.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from actor_evidence import (CHANNEL_ORDER, CHANNEL_TOOL_ORDER,
                            TOOL_SIGNAL_SOURCE, EvidenceDeliveryError)
import tool_acl as ACL


def acquisition_order() -> list[tuple[str, str]]:
    """The preregistered (channel, tool) acquisition order. Task-independent,
    arm-independent, actor-independent."""
    return [(ch, tool) for ch in CHANNEL_ORDER for tool in CHANNEL_TOOL_ORDER[ch]]


ACQUISITION_TOOL_COUNT = len(acquisition_order())


@dataclass(frozen=True)
class RoundSnapshot:
    """One immutable acquisition of every channel for one round."""
    round_id: int
    run_id: str
    tools: dict[str, dict]           # tool -> {text, sha256, chars, rows, ...}
    order: list[tuple[str, str]]
    db_identity: dict | None
    observer_silenced: bool
    acquired_at: str
    snapshot_sha256: str
    acquisition_query_count: int

    def text(self, tool: str) -> str:
        return self.tools[tool]["text"]

    def sha(self, tool: str) -> str:
        return self.tools[tool]["sha256"]

    def to_record(self, include_text: bool = True) -> dict:
        return {
            "round": self.round_id, "run_id": self.run_id,
            "snapshot_sha256": self.snapshot_sha256,
            "acquisition_query_count": self.acquisition_query_count,
            "acquisition_order": [list(x) for x in self.order],
            "observer_silenced": self.observer_silenced,
            "db_identity": self.db_identity, "acquired_at": self.acquired_at,
            "tools": {t: (v if include_text
                          else {k: x for k, x in v.items() if k != "text"})
                      for t, v in self.tools.items()},
        }


class EvidenceSnapshotManager:
    """Acquires one snapshot per round and serves every actor from it."""

    def __init__(self, backend: Any, run_id: str, acl_cfg: dict,
                 require_observer_silence: bool = True) -> None:
        self.backend = backend
        self.run_id = run_id
        self.acl_cfg = acl_cfg
        self.require_observer_silence = require_observer_silence
        self.snapshots: dict[int, RoundSnapshot] = {}
        self.deliveries: list[dict] = []

    # -- acquisition --------------------------------------------------------
    def acquire(self, round_id: int, now: str = "") -> RoundSnapshot:
        """Exactly one acquisition pass per round. Idempotent: a second call
        for the same round returns the SAME snapshot rather than re-querying,
        which is what makes the query count independent of the actor count."""
        if round_id in self.snapshots:
            return self.snapshots[round_id]

        silenced = False
        silence = getattr(self.backend, "silence_observer", None)
        if callable(silence):
            silenced = bool(silence())
        if self.require_observer_silence and not silenced:
            raise EvidenceDeliveryError(
                "observer statement tracking could not be silenced for the "
                "acquisition session; refusing to acquire evidence that would "
                "record its own reads into the projections it serves "
                "(F-EVIDENCE-ACQUISITION-CONFOUND-01). Fail-closed.")

        tools: dict[str, dict] = {}
        order = acquisition_order()
        for idx, (channel, tool) in enumerate(order):
            try:
                text = self.backend.observe(tool)
            except Exception as e:
                raise EvidenceDeliveryError(
                    f"approved tool {tool!r} of {channel} failed during round "
                    f"{round_id} acquisition: {type(e).__name__}: {e}; failing "
                    "closed rather than serving a partial snapshot") from e
            tools[tool] = {
                "channel": channel, "tool": tool, "text": text,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "chars": len(text),
                "rows": max(len(text.splitlines()) - 1, 0),
                "truncated": False,
                "acquisition_index": idx,
                "signal_source": TOOL_SIGNAL_SOURCE.get(tool, "live_view"),
            }

        identity = None
        ident_fn = getattr(self.backend, "identity_summary", None)
        if callable(ident_fn):
            identity = ident_fn()

        digest = hashlib.sha256(json.dumps(
            [[c, t, tools[t]["sha256"]] for c, t in order],
            separators=(",", ":")).encode()).hexdigest()

        snap = RoundSnapshot(
            round_id=round_id, run_id=self.run_id, tools=tools, order=order,
            db_identity=identity, observer_silenced=silenced,
            acquired_at=now, snapshot_sha256=digest,
            acquisition_query_count=len(order))
        self.snapshots[round_id] = snap
        return snap

    # -- delivery -----------------------------------------------------------
    def deliver(self, snapshot: RoundSnapshot, arm: str, role: str,
                actor_id: str, acl_log: list | None = None,
                stage: str = "act") -> dict:
        """Slice this actor's entitlement out of the ONE round snapshot."""
        allowed = ACL.authorized_channels(arm, role, self.acl_cfg)
        channels: dict[str, Any] = {}
        parts: list[str] = []
        deliveries: list[dict] = []
        for channel in CHANNEL_ORDER:
            if channel not in allowed:
                continue
            tool_texts: list[str] = []
            for tool in CHANNEL_TOOL_ORDER[channel]:
                ACL.enforce(arm, role, tool, self.acl_cfg,
                            acl_log if acl_log is not None else [])
                entry = snapshot.tools[tool]
                deliveries.append({
                    "actor_id": actor_id, "role": role, "rc_arm": arm,
                    "channel": channel, "tool": tool,
                    "signal_source": entry["signal_source"],
                    "delivered_text": entry["text"],
                    "delivered_sha256": entry["sha256"],
                    "chars": entry["chars"], "rows": entry["rows"],
                    "truncated": False,
                    "db_identity": snapshot.db_identity,
                    "run_id": self.run_id, "round": snapshot.round_id,
                    "stage": stage,
                    "snapshot_sha256": snapshot.snapshot_sha256,
                    "acquisition_index": entry["acquisition_index"],
                })
                label = f"[{channel} / {tool}"
                if entry["signal_source"] == "auxiliary_statement_history":
                    label += " | signal_source=auxiliary_statement_history"
                label += "]"
                tool_texts.append(f"{label}\n{entry['text']}")
            channels[channel] = {"tools": CHANNEL_TOOL_ORDER[channel],
                                 "n_tools": len(tool_texts)}
            parts.append(f"=== {channel} ===\n" + "\n".join(tool_texts))

        self.deliveries.extend(deliveries)
        return {
            "arm": arm, "role": role, "actor_id": actor_id,
            "authorized_channels": sorted(allowed), "channels": channels,
            "deliveries": deliveries,
            "rendered_text": ("\n\n".join(parts) if parts else ""),
            "snapshot_sha256": snapshot.snapshot_sha256,
        }

    # -- audit --------------------------------------------------------------
    def acquisition_audit(self) -> dict:
        """Proof material for arm-invariance: how many queries were issued, in
        what order, and whether every actor sharing a tool in a round got a
        byte-identical projection."""
        per_round_hash_consistency = {}
        for rid, snap in self.snapshots.items():
            by_tool: dict[str, set] = {}
            for d in self.deliveries:
                if d["round"] == rid:
                    by_tool.setdefault(d["tool"], set()).add(d["delivered_sha256"])
            per_round_hash_consistency[rid] = {
                "tools_delivered": len(by_tool),
                "max_distinct_hashes_per_tool": (
                    max((len(v) for v in by_tool.values()), default=0)),
                "all_actors_identical": all(len(v) == 1 for v in by_tool.values()),
                "snapshot_sha256": snap.snapshot_sha256,
            }
        return {
            "schema": "arm-invariant-acquisition-audit-v1",
            "acquisition_tool_count_per_round": ACQUISITION_TOOL_COUNT,
            "acquisition_order": [list(x) for x in acquisition_order()],
            "rounds_acquired": sorted(self.snapshots),
            "total_acquisition_queries": (
                ACQUISITION_TOOL_COUNT * len(self.snapshots)),
            "total_deliveries": len(self.deliveries),
            "observer_silenced": all(s.observer_silenced
                                     for s in self.snapshots.values()),
            "per_round": per_round_hash_consistency,
            "invariant": ("acquisition depends only on the round count; the RC "
                          "arm and the actor count change only the delivered "
                          "subset"),
        }
