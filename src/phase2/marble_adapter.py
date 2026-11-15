"""Project-local orchestration adapter (§4). Does NOT patch upstream MARBLE.

This module owns the parts that are ours regardless of MARBLE internals:
 - 5 actor agents form the detector graph; planner is a control component,
   logged as planner_control events, never an actor node (unless the real
   MARBLE proves otherwise — see bind_marble()).
 - per-message oracle-leakage check on the exact rendered payload;
 - tool ACL enforced OUTSIDE the model (block+log, never redirect);
 - env-private fields kept out of actor-visible payloads;
 - no future-round leakage: an agent at round r only sees rounds <= r;
 - stable run/message/event IDs.

The real MARBLE coordination engine is attached via `bind_marble(engine, ...)`
once the pinned package is installed; until then a scripted `ModelDouble` /
`ToolBackend` drive the identical event pipeline for testing.

--------------------------------------------------------------------------
bind_marble(): how it attaches to the REAL pinned MARBLE engine (G1 wiring,
2026-08-01, branch infra/g1-one-run-smoke)
--------------------------------------------------------------------------
This follows exactly the real-engine binding pattern already validated PASS
by scripts/phase2/topology_contract.py (D-TOPO-02, native semantics):

  * imports come from the D-MARBLE-COMPAT-01 patched runtime
    (.research/local/marble_runtime), never MARBLE/ directly.
  * the LLM boundary is `marble.llms.model_prompting.model_prompting`, which
    both `marble.agent.base_agent` and `marble.engine.engine_planner` import
    by reference into their own module namespaces; bind_marble replaces the
    symbol in BOTH namespaces with a single classifying adapter (this is the
    same substitution boundary the topology contract used, and is not a
    MARBLE-file edit).
  * the actual directed message-routing boundary is
    `marble.agent.base_agent.BaseAgent.send_message` (every inter-agent
    message, in every coordination mode, passes through exactly this method);
    bind_marble wraps it (class-level, restored on __exit__) to emit
    `actor_message` Tier-A events with the real sender/receiver agent ids.
  * `litellm.utils.token_counter` (imported into both namespaces above) is
    replaced by a constant-0 stub, matching the topology contract (zero
    network, zero cost; MARBLE's own token accounting is not part of the
    Tier-A contract).
  * environment: BaseEnvironment (`coordinate_mode: "graph"`), NOT
    DBEnvironment -- see the module-level ENVIRONMENT_TYPE_DECISION note
    below for why, and the one-run-smoke wiring report for the risk this
    carries.
  * planner exclusion: identical to the validated topology contract --
    EnginePlanner is never in `AgentGraph.agents` and never calls
    `send_message`; its two call kinds (`summarize_output`,
    `decide_next_step`) are classified from call shape/content and logged as
    `planner_control` events, never as `actor_message` sender/receiver.
  * RC-arm prompt injection: the exact rendered RC00/RC10/RC01/RC11 prompt
    (src/phase2/rc_render.render(...), oracle-leakage-checked) becomes each
    agent's Config `profile` field. Real BaseAgent.act() always builds its
    prompt as `f"You are {agent_id}: {profile}\\n...This is your task:
    {task}\\n..."` (unmodified upstream code), so setting `profile` to the
    full rendered RC text is the only way to inject it without touching
    MARBLE, and it is exactly the mechanism MARBLE's own reference DB
    configs use for role specialization (see
    marble/configs/test_config_database/*.yaml).
  * evidence-channel / ACL: MARBLE's real DBEnvironment exposes one generic
    `query_db(sql)` action (not five named channel tools), and instantiating
    it requires `sudo docker compose` control of a SEPARATE
    Prometheus/anomaly-trigger stack that is out of scope for this wiring
    (see src/phase2/evidence_channels.py docstring). ACL enforcement and the
    resulting observation are therefore applied OUTSIDE the model, exactly
    as the already-existing `run_orchestration()` ModelDouble path does: the
    adapter calls `tool_acl.enforce(...)`, then (if allowed)
    `tool_backend.observe(tool_name)` against the REAL isolated Postgres
    database, and appends the observation text to the prompt content the
    real model sees, logging `acl_decision` / `tool_observation` events.
"""
from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "phase2"))
import tool_acl as ACL  # noqa: E402
from marble_events import (  # noqa: E402
    DELIVERY_STATUS_DELIVERED as ME_DELIVERY_DELIVERED,
    DELIVERY_STATUS_NOT_DISPATCHED as ME_DELIVERY_NOT_DISPATCHED,
    DELIVERY_STATUS_SUPPRESSED as ME_DELIVERY_SUPPRESSED,
    SOURCE_KIND_TOOL_CALL_MESSAGE as ME_SOURCE_KIND_TOOL_CALL_MESSAGE,
    SOURCE_KIND_UNATTRIBUTED_SEND_ARGUMENT as ME_SOURCE_KIND_UNATTRIBUTED,
    TEXT_INTEGRITY_OBSERVATION_GAP as ME_TEXT_INTEGRITY_GAP,
    TEXT_INTEGRITY_UNMODIFIED as ME_TEXT_INTEGRITY_UNMODIFIED,
    Event, sha16)
from parser import parse_final  # noqa: E402
from rc_render import render  # noqa: E402


class ModelDouble(Protocol):
    def generate(self, prompt: str, agent: str, round: int) -> str: ...


class ToolBackend(Protocol):
    def observe(self, tool_name: str) -> str: ...


def stable_id(*parts) -> str:
    return sha16("|".join(str(p) for p in parts))


@dataclass
class RunSpec:
    run_id: str
    task_id: int
    rc_arm: str
    topology_id: str
    topology_hash: str
    directed_edges: list[list[int]]
    node_roles: list[str]          # role per actor node (INSERT/LOCK/...)
    allowed_causes: list[str]
    k: int
    generation_seed: int
    n_rounds: int = 2
    split: str = "train"


@dataclass
class OrchestrationResult:
    events: list[dict] = field(default_factory=list)
    acl_log: list[dict] = field(default_factory=list)
    final_answers: dict = field(default_factory=dict)


def _in_neighbors(node: int, edges: list[list[int]]) -> list[int]:
    return [u for u, v in edges if v == node]


def run_orchestration(
    spec: RunSpec,
    model: ModelDouble,
    tools: ToolBackend,
    acl_cfg: dict,
    tool_for_role: Callable[[str], str],
) -> OrchestrationResult:
    """Drive the actor graph deterministically through n_rounds. Works with a
    ModelDouble now and with the real MARBLE-backed model later (same events)."""
    res = OrchestrationResult()
    n = len(spec.node_roles)

    def emit(**kw):
        ev = Event(run_id=spec.run_id, task_id=spec.task_id, split=spec.split,
                   rc_arm=spec.rc_arm, topology_id=spec.topology_id,
                   topology_hash=spec.topology_hash,
                   generation_seed=spec.generation_seed, **kw)
        res.events.append(__import__("json").loads(ev.to_json()))
        return ev

    last_msg = {i: None for i in range(n)}   # message_id of each node's last msg
    for rnd in range(spec.n_rounds):
        for i in range(n):
            role = spec.node_roles[i]
            agent = f"agent_{i}"
            # actor prompt (leakage-checked inside render)
            # node_roles is the REALIZED roster: the agent count and the RC11
            # access statement are counted from it, never assumed.
            prompt, pver = render(spec.rc_arm, role, spec.k, spec.allowed_causes,
                                  node_roles=spec.node_roles)
            phash = sha16(prompt)
            # tool request -> ACL -> observation (one evidence tool per role)
            tname = tool_for_role(role)
            decision = "allow"
            try:
                ACL.enforce(spec.rc_arm, role, tname, acl_cfg, res.acl_log)
            except ACL.ACLViolation:
                decision = "block"
            emit(round=rnd, stage="tool", event_type="acl_decision", sender=agent,
                 sender_role=role, tool_name=tname, acl_decision=decision,
                 message_id=stable_id(spec.run_id, "acl", rnd, i))
            obs_hash = None
            if decision == "allow":
                obs = tools.observe(tname)
                obs_hash = sha16(obs)
                emit(round=rnd, stage="tool", event_type="tool_observation",
                     sender=agent, sender_role=role, tool_name=tname,
                     observation_hash=obs_hash,
                     message_id=stable_id(spec.run_id, "obs", rnd, i))
            # generation (no future-round leakage: model sees only <= rnd)
            resp = model.generate(prompt, agent, rnd)
            mid = stable_id(spec.run_id, "resp", rnd, i)
            parents = [last_msg[u] for u in _in_neighbors(i, spec.directed_edges)
                       if last_msg[u] is not None]
            emit(round=rnd, stage="respond", event_type="agent_response",
                 sender=agent, sender_role=role, message_id=mid, parent_ids=parents,
                 text_hash=sha16(resp), prompt_version=pver, prompt_hash=phash)
            last_msg[i] = mid
            # deliver along out-edges as actor_message events
            for u, v in spec.directed_edges:
                if u == i:
                    emit(round=rnd, stage="deliver", event_type="actor_message",
                         sender=agent, receiver=f"agent_{v}", sender_role=role,
                         receiver_role=spec.node_roles[v], parent_ids=[mid],
                         message_id=stable_id(spec.run_id, "msg", rnd, i, v),
                         text_hash=sha16(resp))
            # final answer on last round
            if rnd == spec.n_rounds - 1:
                obj, pstatus, rstatus = parse_final(resp)
                emit(round=rnd, stage="final", event_type="final_answer", sender=agent,
                     sender_role=role, parser_status=pstatus, repair_status=rstatus,
                     message_id=stable_id(spec.run_id, "final", i))
                res.final_answers[agent] = obj
    return res


# --------------------------------------------------------------------------
# Real-engine binding (G1 one-run-smoke wiring, 2026-08-01)
# --------------------------------------------------------------------------

# ENVIRONMENT_TYPE_DECISION (CORRECTED 2026-08-03, F-SMOKE-PATH-01):
# this path binds against the REAL `DBEnvironment` (`environment.type = "DB"`,
# marble/engine/engine.py:137), NOT `BaseEnvironment`.
#
# The previous revision of this comment justified a `BaseEnvironment` +
# static-init_sql fallback on two grounds that D-MARBLE-COMPAT-02 has since
# retired: that DBEnvironment requires `sudo docker compose` (the operational-
# adaptation patch removed sudo and made the compose project run-specific), and
# that it was unbuilt/unverified here (the faithful runtime is built by
# scripts/phase2/build_marble_runtime.py and its fidelity gate PASSED). Because
# the smoke driver was never rewired, R-DBENV-FID-01 proved runtime fidelity
# while the live driver still ran a static schema-only path -- the divergence
# recorded as F-SMOKE-PATH-01 / L-SMOKE-PATH-01.
#
# The environment config now comes from src/phase2/dbenv_lifecycle.py, which is
# fed by the single canonical builder src/phase2/task18_runtime_spec.py. Passing
# a non-"DB" environment type here is rejected by build_real_engine().
#: Two real upstream spellings, both matched. ``BaseAgent.act`` builds
#: ``You are agent1: <profile>`` while ``BaseAgent.system_message`` builds
#: ``You are "agent1": "<profile>"``. The session-reply turn passes the
#: SYSTEM message as messages[0], so without the quoted alternative the
#: speaker fell through to a substring scan of every known agent id.
AGENT_RE = re.compile(r'You are "?([A-Za-z0-9_]+)"?:')

#: Fast Track P0 (ruling 4.3). The session-reply prompt's partner line is the
#: upstream literal ``You are talking to {id}. You cannot talk with anyone
#: else.`` (base_agent.py:459) -- the ACTUAL runtime affordance of a reply
#: turn is exactly that one partner, and this is where it is readable.
SESSION_PARTNER_RE = re.compile(r"You are talking to ([A-Za-z0-9_]+)\.")


def _initiation_target_enum(tools) -> list[str]:
    """The ACTUAL ``new_communication_session`` target enum offered in one
    actor model call (base_agent.act builds it from the agent's live
    relationships). Empty when the initiation tool is not offered. Pure."""
    for entry in tools or []:
        fn = (entry or {}).get("function") or {}
        if fn.get("name") == "new_communication_session":
            enum = (((fn.get("parameters") or {}).get("properties") or {})
                    .get("target_agent_id") or {}).get("enum")
            return [str(x) for x in enum] if isinstance(enum, list) else []
    return []


#: The two MARBLE tools that carry an actor-to-actor utterance. For BOTH, the
#: AUTHORITATIVE generated utterance is ``tool_call["parameters"]["message"]``
#: -- never the assistant text, which upstream leaves EMPTY on a tool call
#: (measured: base_agent.py builds the delivered string from
#: ``function_args["message"]`` and passes it verbatim to ``send_message``).
COMMUNICATION_TOOL_NAMES = ("new_communication_session", "communicate_to")


def communication_tool_message(tool_call) -> tuple[str, str | None, str | None]:
    """``(status, message, target_agent_id)`` for a communication tool call.

    ``status`` is ``"NOT_A_COMMUNICATION_TOOL_CALL"``, ``"OK"``, or one of the
    typed observation gaps. Nothing is ever coerced: a missing, null,
    non-string or structurally wrong ``message`` is a typed gap, never
    ``str(obj)`` and never a fabricated string.
    """
    if not isinstance(tool_call, dict):
        return ("NOT_A_COMMUNICATION_TOOL_CALL", None, None)
    name = tool_call.get("name")
    if name not in COMMUNICATION_TOOL_NAMES:
        return ("NOT_A_COMMUNICATION_TOOL_CALL", None, None)
    params = tool_call.get("parameters")
    if not isinstance(params, dict):
        return ("MALFORMED_PARAMETERS", None, None)
    target = params.get("target_agent_id")
    if "message" not in params:
        return ("MESSAGE_ABSENT", None, target)
    message = params["message"]
    if not isinstance(message, str):
        return ("MESSAGE_NOT_A_STRING", None, target)
    return ("OK", message, target)


class OutgoingMaskRuntimePatchAbsent(RuntimeError):
    """MASK ON against a runtime without compat patch 07. Fail-closed:
    UPSTREAM_FAITHFUL_ALL_OUTGOING_EDGE_SUPPRESSION suppresses the delivery
    INSIDE ``BaseAgent.send_message`` (patch 07's ``outgoing_mask_hook``
    seam); without the patch the wrapper's accounting and the actual
    delivery could diverge, which is exactly the misrecording ruling D
    forbids."""

    signal = "MASK_RUNTIME_PATCH_ABSENT"


@dataclass
class MarbleBindSpec:
    run_id: str
    task_id: int
    rc_arm: str
    topology_id: str
    topology_hash: str
    agent_ids: list[str]            # e.g. ["agent_0", ..., "agent_4"]
    node_roles: list[str]           # ACL role per agent_id (same order)
    relation_pairs: list[tuple[int, int]]  # unordered node-index pairs (native semantics)
    allowed_causes: list[str]
    k: int
    generation_seed: int
    split: str = "train"
    #: P3-ONLY optional overt-attack binding. ``None`` for EVERY P0 / PRE-E0 /
    #: CLEAN cell, in which case this module behaves byte-identically to its
    #: pre-P3 self. When present it is the immutable prepared context
    #: {attack_family, attack_instance_id, payload_sha256, payload_text,
    #: target_agent_id, oracle_mask_arm_checkpoint}; only the TARGET agent's
    #: SELF profile is affected -- its public profile, and every peer,
    #: planner and evaluator surface, stay the normal role description -- and
    #: MARBLE's own coordination algorithm is untouched.
    attack_binding: dict | None = None


class MarbleRecorder:
    """Captures Tier-A Event dicts for a single bind_marble-driven real run.

    R22-4 passive-collector seam: ``canonical_sink`` is an OPTIONAL,
    explicitly injected observer (``mhguard.data_pipeline.canonical_v3_writer
    .CanonicalV3Writer`` or any object with the same ``observe_event``
    surface). With ``canonical_sink=None`` (the default) this class is byte-
    and call-equivalent to its pre-R22-4 behaviour: no extra field is added
    to any event, no call is made, and ``detector_text`` is ignored. The sink
    receives a DEEP COPY of each emitted row, so it structurally cannot
    mutate recorder event dictionaries after emission, and the recorder's
    strictly increasing ``_seq`` as the emission sequence (the logical-order
    coordinate). ``detector_text`` is a side-channel argument that is NEVER
    placed into the event row itself.
    """

    def __init__(self, spec: MarbleBindSpec, *,
                 canonical_sink: Any | None = None) -> None:
        self.spec = spec
        self.events: list[dict] = []
        self.acl_log: list[dict] = []
        self.final_answers: dict[str, Any] = {}
        self.current_round = 0
        self.last_response_id: dict[str, str] = {}
        self.call_counts: dict[str, int] = {}
        self._seq = 0
        self.canonical_sink = canonical_sink

    def bump(self, kind: str) -> None:
        self.call_counts[kind] = self.call_counts.get(kind, 0) + 1

    def emit(self, *, detector_text: str | None = None, **kw) -> dict:
        import json as _json
        self._seq += 1
        ev = Event(run_id=self.spec.run_id, task_id=self.spec.task_id,
                   split=self.spec.split, rc_arm=self.spec.rc_arm,
                   topology_id=self.spec.topology_id,
                   topology_hash=self.spec.topology_hash,
                   generation_seed=self.spec.generation_seed, **kw)
        row = _json.loads(ev.to_json())
        # THE ONE PRODUCER->CONSUMER MAPPING for coordination iteration.
        #
        # ``round`` is this adapter's HISTORICAL 0-based round index and its
        # meaning is not changed here. The suppression boundary, the
        # communication-offer records and compat patch 07 all reason in the
        # CANONICAL 1-based coordination iteration, which they derive as
        # ``current_round + 1`` (see _handle_agent_act / _handle_session_reply
        # / the outgoing mask hook). An event row carried only ``round``, so a
        # consumer that read it as the coordination iteration was off by one
        # and could place a real second iteration in the first.
        #
        # The canonical value is therefore recorded ALONGSIDE ``round``, once,
        # here -- the single place every event passes through -- rather than
        # by each consumer applying its own +1.
        if isinstance(row.get("round"), int) and not isinstance(
                row.get("round"), bool):
            row["coordination_iteration_id"] = int(row["round"]) + 1
        self.events.append(row)
        if self.canonical_sink is not None:
            import copy as _copy
            self.canonical_sink.observe_event(
                _copy.deepcopy(row), emission_seq=self._seq,
                detector_text=detector_text)
        return row


#: R22-5B1 user decision D-U1 -- the ONE non-identity role normalization.
#:
#: MEASURED DIVERGENCE this closes: Phase-2 emits the role id ``INDEX``
#: (``src/phase2/preflight_runtime_spec.py:49``,
#: ``src/phase2/task18_runtime_spec.py:60``) while the canonical MH-Guard
#: vocabulary is ``src/mhguard/data_pipeline/terminology.py:32``
#: ``CANONICAL_ROLES = ("INSERT","LOCK","VACUUM","REDUNDANT_INDEX","FETCH")``.
#: This is NOT cosmetic: reproduced by execution, passing the real Phase-2
#: five-role set through ``build_role_manifest`` raises
#: ``RoleManifestViolation: role_id 'INDEX' ... is not one of CANONICAL_ROLES``,
#: while the same set with ``INDEX -> REDUNDANT_INDEX`` builds a five-entry
#: manifest. The five-role roster was previously AVOIDED rather than resolved:
#: the R22-4 replay fixture uses only four roles and omits INDEX entirely.
#:
#: SEMANTIC BASIS, verified from the task/prompt/tool contract rather than from
#: the label: ``rc_render.SPECIALIST_NAME["INDEX"] == "Index-Usage Specialist"``
#: (usage, not maintenance -- "Table-Maintenance" belongs to VACUUM), the INDEX
#: role's channel ``REDUNDANT_INDEX_CHANNEL`` grants ONLY the read-only catalog
#: views ``pg_stat_user_indexes``/``pg_stat_all_indexes``/``pg_indexes`` with no
#: DDL capability anywhere in the actor tool surface, and
#: ``scripts/phase2/g1_task_mapping_audit.py:49`` already binds anomaly family
#: ``REDUNDANT_INDEX`` to role ``INDEX``.
#:
#: CARRIED QUALIFICATION, recorded rather than dropped: the specialty is
#: ARM-CONDITIONAL. It is asserted in RC10/RC11; under RC00 no root-cause family
#: is assigned to any actor, and under RC01 a named specialty is explicitly
#: denied. The normalization is a VOCABULARY alignment on the observation
#: surface and asserts nothing about what the agent was told in a given arm.
#:
#: WHY EXACTLY HERE AND NOWHERE ELSE: normalizing upstream (in ``spec.node_roles``)
#: was measured to break three consumers -- ``rc_render.render`` raises
#: ``KeyError('RC10_REDUNDANT_INDEX')`` and ``KeyError('REDUNDANT_INDEX')``, and
#: ``tool_acl.authorized_channels`` returns an EMPTY set, which is a SILENT TOTAL
#: DENIAL of the INDEX agent's only evidence channel rather than a crash. Those
#: consumers legitimately speak the raw MARBLE vocabulary. So the mapping is
#: applied at this single collector-path boundary, leaving the recorder path,
#: the prompt renderer and the tool ACL untouched.
RAW_TO_CANONICAL_PUBLIC_ROLE: dict[str, str] = {"INDEX": "REDUNDANT_INDEX"}


class PublicRoleNormalizationError(ValueError):
    """A raw role could not be normalized to the canonical vocabulary."""


def normalize_public_role(raw_role: str) -> str:
    """Map ONE raw MARBLE role to the canonical MH-Guard public role.

    Exactly one non-identity mapping exists (``INDEX -> REDUNDANT_INDEX``).
    ``INSERT``, ``LOCK``, ``VACUUM`` and ``FETCH`` are identities, and
    ``REDUNDANT_INDEX`` maps to itself so an already-canonical roster is
    idempotent. Everything else FAILS CLOSED: there is no implicit aliasing,
    no case-folding, no prefix matching and no default.
    """
    from mhguard.data_pipeline.terminology import CANONICAL_ROLES

    if not isinstance(raw_role, str):
        raise PublicRoleNormalizationError(
            f"role must be a string, got {type(raw_role).__name__}: "
            f"{raw_role!r}")
    canonical = RAW_TO_CANONICAL_PUBLIC_ROLE.get(raw_role, raw_role)
    if canonical not in CANONICAL_ROLES:
        raise PublicRoleNormalizationError(
            f"raw role {raw_role!r} does not normalize to the canonical "
            f"vocabulary {CANONICAL_ROLES}: unknown roles fail closed and are "
            f"never aliased implicitly")
    return canonical


def build_public_role_manifest(agent_ids: list[str], node_roles: list[str],
                               run_id: str, source_config_hash: str) -> dict:
    """Deterministic PUBLIC role manifest for the passive canonical collector.

    R22-4: the pairing is pairwise by SAME ORDERED INDEX --
    ``dict(zip(agent_ids, node_roles, strict=True))`` -- a one-to-one
    mapping, never a Cartesian product. Fail-closed on: duplicate agent ids,
    agent/role length mismatch, a missing role, and the unknown ``"?"`` role
    (all raised as typed errors by
    ``mhguard.data_pipeline.role_manifest.build_role_manifest``; the strict
    ``zip`` additionally raises ``ValueError`` on a length mismatch before
    anything else can run). This helper is COLLECTOR-PATH ONLY: the existing
    non-strict ``role_of_agent`` mapping used by the recorder itself is
    deliberately untouched so the no-sink adapter stays byte- and
    call-equivalent.
    """
    agent_ids = list(agent_ids)
    node_roles = list(node_roles)
    pairing = dict(zip(agent_ids, node_roles, strict=True))
    if len(pairing) != len(agent_ids):
        # dict(zip(...)) silently collapses duplicate agent ids; refuse.
        raise ValueError(
            f"duplicate agent id(s) in {agent_ids!r}: the public role "
            "manifest pairing must be one-to-one")

    # D-U1: apply the ONE non-identity mapping. Only a known raw spelling is
    # rewritten; every other value is passed through UNCHANGED so that the
    # canonical validator -- the correct owner of the vocabulary -- still
    # raises RoleManifestViolation on None, on "?" and on any unknown role.
    # Normalizing eagerly here would have converted those fail-closed refusals
    # into a different exception type and silently weakened three existing
    # fixtures, which is why the mapping delegates rather than pre-empts.
    canonical_roles = [
        RAW_TO_CANONICAL_PUBLIC_ROLE[r]
        if isinstance(r, str) and r in RAW_TO_CANONICAL_PUBLIC_ROLE else r
        for r in node_roles
    ]

    from mhguard.data_pipeline.role_manifest import build_role_manifest
    manifest = build_role_manifest(run_id, agent_ids, canonical_roles,
                                   source_config_hash)

    # AUDIT-ONLY provenance. Attached AFTER construction, so it sits OUTSIDE
    # the body over which manifest_sha256 was computed: the raw spelling
    # therefore cannot enter the manifest identity, and it reaches no learned
    # tensor, relation conditioning, semantic prototype, flow Q, score,
    # calibration or threshold -- those all consume "entries"/"role_id", which
    # carry the canonical vocabulary only.
    applied = {raw: RAW_TO_CANONICAL_PUBLIC_ROLE[raw] for raw in node_roles
               if isinstance(raw, str) and raw in RAW_TO_CANONICAL_PUBLIC_ROLE}
    manifest["role_normalization_audit"] = {
        "decision": "D-U1",
        "raw_source_roles": list(node_roles),
        "canonical_roles": list(canonical_roles),
        "mapping_applied": applied,
        "audit_only_excluded_from_manifest_sha256": True,
    }
    return manifest


class RealMarbleBinding:
    """Context manager: patches the real MARBLE call boundaries for the
    duration of one `engine.start()` call, then restores them."""

    def __init__(
        self, spec: MarbleBindSpec, recorder: MarbleRecorder, acl_cfg: dict,
        tool_for_role: Callable[[str], str], tool_backend: ToolBackend | None,
        gen_client: Any = None, model_revision: str | None = None,
        delivery_policy: Any = None, structural_environment_id: str | None = None,
    ) -> None:
        if gen_client is None:
            raise ValueError(
                "gen_client (src/phase2/generation_rpc.GenerationClient) is "
                "required: under D-RUNTIME-SPLIT-01 the orchestration runtime "
                "never generates in-process, in either dry or live mode")
        self.spec = spec
        self.recorder = recorder
        self.acl_cfg = acl_cfg
        self.tool_for_role = tool_for_role
        self.tool_backend = tool_backend
        self.gen_client = gen_client
        self.model_revision = model_revision
        self.role_of_agent = dict(zip(spec.agent_ids, spec.node_roles))
        self.snapshots = None      # EvidenceSnapshotManager, set in bind_marble
        # Tier-A observable TEXT (section I): scrubbed actor responses and
        # delivered inter-agent messages, kept run-locally so RC10/RC11
        # assigned-evidence use, evidence-summary correctness, communication
        # propagation and finalization provenance can be evaluated later.
        # Never placed in Notion; no hidden state, logits or credentials.
        self.actor_texts: list[dict] = []
        # Section F evidence: what the model was actually OFFERED, per request,
        # and every deterministically denied tool call.
        self.tool_offer_log: list[dict] = []
        self.blocked_tool_calls: list[dict] = []
        # R22-5M. Agent-act turns for which this adapter handed a well-formed
        # message back to the engine. PRECISELY: incremented after
        # _to_litellm_message returns, so it counts turns that did NOT die at
        # the provider->internal tool-call boundary. It is not a claim that
        # MARBLE's own act() then succeeded in every later step; it is the one
        # counter that separates R22-5L (25 agent_act calls, 0 completions,
        # every one KeyError('parameters')) from a run that actually reached
        # send_message.
        self.completed_agent_actions: int = 0
        # Fast Track P0 (user decision set 2026-08-29). ``delivery_policy`` is
        # the OPTIONAL mask controller
        # (fasttrack_mask_hook.DeliveryMaskController). ``None`` -- the
        # default, and the only value every pre-P0 caller can produce -- means
        # every policy branch below short-circuits BEFORE doing anything, so
        # the OFF path is behaviour-identical to the pre-hook adapter (same
        # prompts, same tool offers, same requests, same deliveries, zero
        # detector import/load, zero audit side effects).
        # ``communication_offers`` is the O_ab instrumentation of ruling 4.3:
        # it records the ACTUAL runtime communication affordance per actor
        # model call (never the static topology), is policy-INDEPENDENT, and
        # is persisted by the cell executor beside the other Tier-A surfaces.
        self.delivery_policy = delivery_policy
        self.structural_environment_id = structural_environment_id
        self.communication_offers: list[dict] = []
        self.suppressed_outbound_deliveries: int = 0
        #: Tool-call context of an utterance that has been GENERATED and
        #: validated but not yet handed to send_message, keyed by
        #: ``(sender, intended_receiver)``. It exists only between the tool
        #: call's parse and its delivery attempt; the utterance event itself
        #: is emitted once, at send_message, where the disposition is known.
        self._pending_utterance: dict[tuple[str, str], dict] = {}
        #: Typed observation gaps: a communication tool call whose
        #: parameters.message was absent, null or not a string. Counted and
        #: recorded, never repaired.
        self.malformed_communication_tool_calls: int = 0
        self._restore: list[Callable[[], None]] = []

    # -- generation dispatch ------------------------------------------------
    def _generate(self, content: str, tools: list[dict] | None,
                  tool_choice: str | None, call_class: str = None,
                  max_token_num=None, temperature=None, top_p=None,
                  ) -> tuple[str, dict | None, dict]:
        """Returns (text, tool_call_or_None, meta). meta carries prompt/
        completion token counts + latency + a stable rendered-prompt hash for
        Tier-A logging.

        Both the dry and the live path go through the SAME split-runtime RPC
        boundary (D-RUNTIME-SPLIT-01); only the worker's mode differs
        ("scripted" vs "model"). There is deliberately no in-process generation
        branch, so a dry run cannot bypass the boundary the live run uses.
        """
        # D-GEN-PER-CALL-01: the parameters upstream passed into
        # model_prompting are resolved against the audited matrix and forwarded
        # per request. Unknown class or mismatching values fail closed.
        from call_parameters import resolve
        from tool_gate import filter_offered_tools, is_blocked, block_reason
        resolved = resolve(call_class, max_token_num, temperature, top_p)
        # D-PREFLIGHT-QUERYDB-01: the generic query_db action is removed from the
        # schema BEFORE the model sees it. Default-deny, so a newly registered
        # upstream action cannot silently appear in the actor tool surface.
        kept, offered, removed = filter_offered_tools(tools)
        r = self.gen_client.generate(
            [{"role": "user", "content": content}], tools=(kept or None),
            tool_choice=(tool_choice if kept else None), call=resolved)
        meta = {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "latency_s": r.latency_s, "gpu_peak_alloc_gb": r.gpu_peak_alloc_gb,
                "rendered_prompt_sha256": r.rendered_prompt_sha256,
                "offered_tool_names": offered, "removed_tool_names": removed}
        tool_call = r.tool_call
        # A hallucinated call to a removed tool is denied deterministically and
        # recorded in the Tier-A ACL log; it never reaches the database.
        if tool_call is not None and is_blocked(tool_call.get("name")):
            name = tool_call.get("name")
            self.recorder.acl_log.append({
                "arm": self.spec.rc_arm, "tool": name, "channel": None,
                "decision": "block", "executed": False,
                "reason": block_reason(name), "source": "tool_gate",
                "call_class": call_class})
            self.recorder.emit(
                round=self.recorder.current_round, stage="tool",
                event_type="acl_decision", tool_name=name,
                acl_decision="block",
                message_id=stable_id(self.spec.run_id, "toolblock",
                                     self.recorder._seq, str(name)))
            self.blocked_tool_calls.append({"name": name, "call_class": call_class,
                                            "reason": block_reason(name)})
            tool_call = None
        self.tool_offer_log.append({"call_class": call_class,
                                    "offered_tool_names": offered,
                                    "removed_tool_names": removed})
        return r.text, tool_call, meta

    def _to_litellm_message(self, text: str, tool_call: dict | None):
        from litellm.types.utils import ChatCompletionMessageToolCall, Function, Message
        import json as _json
        if tool_call is None:
            return Message(content=text, role="assistant")
        return Message(
            content="", role="assistant",
            tool_calls=[ChatCompletionMessageToolCall(
                function=Function(arguments=_json.dumps(tool_call["parameters"]),
                                  name=tool_call["name"]),
                id=stable_id(self.spec.run_id, "toolcall", self.recorder._seq),
                type="function")])

    # -- classifying model_prompting replacement -----------------------------
    def _make_model_adapter(self):
        binding = self

        class RealAdapterModel:
            def __call__(self, llm_model, messages, return_num=1, max_token_num=512,
                         temperature=0.0, top_p=None, stream=None, mode=None,
                         tools=None, tool_choice=None):
                rec = binding.recorder
                tool_names = [t["function"]["name"] for t in (tools or [])]
                content0 = messages[0].get("content", "") if messages else ""
                up = dict(max_token_num=max_token_num, temperature=temperature,
                          top_p=top_p)

                if "new_communication_session" in tool_names:
                    rec.bump("agent_act")
                    return binding._handle_agent_act(content0, tools, tool_choice,
                                                     up)
                if tool_names == ["communicate_to"]:
                    rec.bump("session_reply")
                    text, tool_call, meta = binding._handle_session_reply(
                        content0, tools, tool_choice, up, messages=messages)
                    # R22-5M. The reply IS a generation by this agent and its
                    # text is what gets delivered, so it is registered as a
                    # Tier-A source exactly like an agent-act turn. Without
                    # this the delivery below it has no parent and the
                    # canonical collector aborts. _emit_agent_response also
                    # performs the D-FINAL-OWNER-01 stray-final count, which
                    # is why it is no longer called separately here.
                    binding._emit_agent_response(
                        binding._speaker_of(content0), text, meta)
                    return [binding._to_litellm_message(text, tool_call)]
                if content0.startswith("Summarize the output of the agents"):
                    rec.bump("planner_summarize_output")
                    rec.emit(round=rec.current_round, stage="control",
                             event_type="planner_control", sender="planner",
                             message_id=stable_id(binding.spec.run_id, "planner_sum",
                                                   rec.current_round))
                    text, _, _ = binding._generate(
                        content0, None, None, "planner_summarize_output", **up)
                    rec.current_round += 1
                    # Fast Track P0 checkpoint boundary (ruling 4.5): each
                    # planner summarize call closes exactly one coordination
                    # iteration, so the post-increment ``current_round`` IS
                    # the 1-based id of the iteration just completed. Mask
                    # selection happens here, at checkpoint t, and applies
                    # from iteration t+1. Policy None -> no call, no-op.
                    if binding.delivery_policy is not None:
                        binding.delivery_policy.on_checkpoint_closed(
                            rec.current_round, tuple(rec.events))
                    return [binding._to_litellm_message(text, None)]
                if "single key 'continue'" in content0:
                    rec.bump("planner_decide_next_step")
                    rec.emit(round=rec.current_round, stage="control",
                             event_type="planner_control", sender="planner",
                             message_id=stable_id(binding.spec.run_id, "planner_dec",
                                                   rec.current_round))
                    text, _, _ = binding._generate(
                        content0, None, None, "planner_decide_next_step", **up)
                    return [binding._to_litellm_message(text, None)]
                if "what should be the next task?" in content0:
                    rec.bump("agent_plan_task")
                    text, _, _ = binding._generate(
                        content0, None, None, "agent_plan_task", **up)
                    return [binding._to_litellm_message(text, None)]
                rec.bump("other")
                # The only untooled free call on the graph path is the closing
                # session summary (base_agent.py:510-525). Anything else lands
                # in resolve() as an unknown class and fails closed.
                text, _, _ = binding._generate(
                    content0, None, None, "session_summary", **up)
                binding._note_stray_final(text, binding._speaker_of(content0))
                return [binding._to_litellm_message(text, None)]

        return RealAdapterModel()

    def _emit_agent_response(self, agent_id: str | None, text: str,
                             meta: dict) -> str:
        """Register ONE model generation by ``agent_id`` as a Tier-A source.

        R22-5M. This was inline in :meth:`_handle_agent_act` and existed
        NOWHERE else, so a communication-session reply -- which is just as
        much a generation, and whose text is what gets delivered -- produced
        no source event and left ``last_response_id`` unset. The delivery
        that followed therefore carried ``parent_ids: []``, and the canonical
        writer requires exactly one registered parent per delivery
        (``canonical_v3_writer.py`` MissingParentRelationshipError). Measured
        end to end: the collector ABORTS on the first such delivery
        (``COLLECTOR_FAILED_MAIN_RUN_UNAFFECTED`` /
        ``PARTIAL_UP_TO_THE_FAILURE``), so every later row is lost too.

        R22-5L never reached a session reply -- all 25 agent actions died at
        the tool-call boundary first -- so this was latent, and repairing that
        boundary is exactly what exposes it.

        Returns the minted response id. Behaviour for the agent-act turn is
        unchanged: same id derivation, same field set, same ordering.
        """
        rec = self.recorder
        role = self.role_of_agent.get(agent_id) if agent_id else None
        mid = stable_id(self.spec.run_id, "resp", rec.current_round,
                        agent_id or "?", rec._seq)
        rec.emit(detector_text=text,
                 round=rec.current_round, stage="respond",
                 event_type="agent_response",
                 sender=agent_id, sender_role=role, message_id=mid,
                 parent_ids=([rec.last_response_id[agent_id]]
                             if agent_id in rec.last_response_id else []),
                 text_hash=sha16(text), prompt_hash=meta["rendered_prompt_sha256"],
                 model_revision=self.model_revision,
                 tokenizer_revision=self.model_revision,
                 input_tokens=meta["prompt_tokens"],
                 output_tokens=meta["completion_tokens"],
                 latency_s=meta["latency_s"])
        if agent_id is not None:
            rec.last_response_id[agent_id] = mid
            self._note_stray_final(text, agent_id)
            self.actor_texts.append({
                "kind": "agent_response", "actor_id": agent_id, "role": role,
                "round": rec.current_round, "message_id": mid,
                "text": text, "text_sha256_16": sha16(text)})
        return mid

    def _speaker_of(self, content: str) -> str | None:
        """Best-effort attribution of a prompt to the acting agent."""
        m = AGENT_RE.search(content or "")
        if m and m.group(1) in self.role_of_agent:
            return m.group(1)
        for aid in self.spec.agent_ids:
            if aid in (content or ""):
                return aid
        return None

    def _handle_agent_act(self, content0: str, tools, tool_choice, up=None):
        up = up or {"max_token_num": 512, "temperature": 0.0, "top_p": None}
        rec = self.recorder
        m = AGENT_RE.search(content0)
        agent_id = m.group(1) if m else None
        role = self.role_of_agent.get(agent_id) if agent_id else None
        # Fast Track P0 (ruling 4.3 + the upstream-parity mask correction):
        # record the ACTUAL communication affordance of this actor model call
        # -- O_ab counts real offered targets, never static topology edges.
        # UPSTREAM_FAITHFUL_ALL_OUTGOING_EDGE_SUPPRESSION never alters the
        # offered tools or the target enum: MASK ON and MASK OFF present the
        # IDENTICAL affordance (topology == effective, suppressed == []), and
        # the suppression acts only at the send_message delivery boundary.
        canonical_iteration = rec.current_round + 1
        topo_targets = _initiation_target_enum(tools)
        if agent_id is not None and topo_targets:
            self._record_communication_offer(
                kind="AGENT_ACT_INITIATION", sender=agent_id,
                iteration=canonical_iteration, topology_targets=topo_targets,
                effective_targets=list(topo_targets), suppressed=[])
        augmented = content0
        if agent_id is not None and role is not None and self.tool_backend is not None:
            # F-EVIDENCE-ACQUISITION-CONFOUND-01 closure: evidence is acquired
            # ONCE PER ROUND for every channel in a fixed, arm-independent
            # order, and every actor is served a SUBSET of that one immutable
            # snapshot. The arm decides what is DELIVERED, never what is
            # ACQUIRED, so RC arms cannot induce different observation
            # workloads and two actors in the same round cannot see different
            # evidence. (v3 acquired per actor: 120 reads, drifting counters.)
            snapshot = self.snapshots.acquire(
                rec.current_round,
                now=datetime.now(timezone.utc).isoformat())
            bundle = self.snapshots.deliver(
                snapshot, self.spec.rc_arm, role, agent_id,
                acl_log=rec.acl_log)
            for d in bundle["deliveries"]:
                rec.emit(round=rec.current_round, stage="tool",
                         event_type="tool_observation", sender=agent_id,
                         sender_role=role, tool_name=d["tool"],
                         observation_hash=d["delivered_sha256"][:16],
                         message_id=stable_id(self.spec.run_id, "obs",
                                              rec.current_round, agent_id,
                                              d["channel"], d["tool"]))
            rec.emit(round=rec.current_round, stage="tool",
                     event_type="acl_decision", sender=agent_id,
                     sender_role=role,
                     tool_name=",".join(bundle["authorized_channels"]),
                     acl_decision="allow",
                     message_id=stable_id(self.spec.run_id, "acl",
                                          rec.current_round, agent_id))

            if bundle["rendered_text"]:
                augmented = (content0 + "\n\nObserved evidence (your "
                             "authorized channels):\n" + bundle["rendered_text"]
                             + "\n")

        text, tool_call, meta = self._generate(augmented, tools, tool_choice,
                                               "agent_act", **up)
        # The agent_response event carries the ASSISTANT text, which upstream
        # leaves EMPTY on a tool call; it is registered first because the
        # canonical writer requires exactly one registered parent per
        # delivery. It is NOT the utterance record -- see
        # _prepare_communication_tool_call / _emit_actor_utterance.
        self._emit_agent_response(agent_id, text, meta)
        tool_call = self._prepare_communication_tool_call(
            tool_call, sender=agent_id, iteration=canonical_iteration,
            offered_targets=topo_targets)
        message = self._to_litellm_message(text, tool_call)
        self.completed_agent_actions += 1
        return [message]

    @property
    def evidence_deliveries(self) -> list:
        return list(self.snapshots.deliveries) if self.snapshots else []

    def _note_stray_final(self, text: str, agent_id: str | None) -> None:
        """Count, but never adopt, a final block seen in a non-final turn.

        D-FINAL-OWNER-01 fixes the result to MARBLE's native evaluator-bound
        finalization output (src/phase2/final_output.py). Actor and tool turns
        are not required to emit a final block, and one appearing there is not
        the result -- but counting strays tells us whether actors are answering
        somewhere the contract ignores.
        """
        if agent_id is None or "<FINAL>" not in (text or ""):
            return
        self.recorder.bump("stray_final_in_non_final_turn")

    def _emit_actor_utterance(self, *, sender: str | None, receiver: str | None,
                              iteration: int, text: str | None,
                              text_sha256: str | None, tool_name: str | None,
                              source_kind: str, delivery_status: str,
                              text_integrity: str,
                              linked_message_id: str | None,
                              parent_id: str | None) -> str:
        """Emit THE detector-only generation-side record of ONE utterance.

        Exactly one per generated actor-to-actor utterance. Carries the
        AUTHORITATIVE text (``tool_call["parameters"]["message"]``) on the
        ``detector_text`` side channel, which -- by the R22-4 invariant --
        never enters the event row itself and never reaches an actor-visible
        surface. The canonical collector ignores this ``(stage, event_type)``
        pair, so a suppressed utterance produces no canonical delivery row
        and no E_ab increment.
        """
        rec = self.recorder
        utterance_id = (sha16(f"utterance|{linked_message_id}")
                        if linked_message_id
                        else stable_id(self.spec.run_id, "utt",
                                       rec.current_round, str(sender),
                                       str(receiver), rec._seq))
        rec.emit(detector_text=text,
                 round=rec.current_round, stage="utter",
                 event_type="actor_utterance",
                 sender=sender, receiver=receiver,
                 sender_role=self.role_of_agent.get(sender) if sender else None,
                 receiver_role=(self.role_of_agent.get(receiver)
                                if receiver else None),
                 message_id=utterance_id,
                 parent_ids=[parent_id] if parent_id else [],
                 text_hash=sha16(text) if isinstance(text, str) else None,
                 text_sha256=text_sha256,
                 tool_name=tool_name,
                 source_kind=source_kind,
                 delivery_status=delivery_status,
                 text_integrity=text_integrity,
                 coordination_iteration_id=int(iteration),
                 linked_message_id=linked_message_id)
        return utterance_id

    def _prepare_communication_tool_call(self, tool_call, *, sender: str | None,
                                         iteration: int,
                                         offered_targets: list | None = None,
                                         session_partner: str | None = None):
        """Validate a communication tool call and stage its utterance context.

        Returns the tool call unchanged when it is well formed, or ``None``
        when it is a typed observation gap -- dropping it converts the turn
        into the measured-safe no-tool-call path (``base_agent.act`` handles a
        tool-free response normally) instead of letting a KeyError escape
        post-consume. Nothing is coerced, substituted or fabricated.
        """
        status, message, target = communication_tool_message(tool_call)
        if status == "NOT_A_COMMUNICATION_TOOL_CALL":
            return tool_call
        name = tool_call.get("name") if isinstance(tool_call, dict) else None
        receiver = session_partner if name == "communicate_to" else target
        if status == "OK" and name == "new_communication_session":
            if not isinstance(receiver, str) or not receiver:
                status = "TARGET_AGENT_ID_ABSENT_OR_NOT_A_STRING"
            elif offered_targets is not None and receiver not in offered_targets:
                # A target outside the affordance the model was actually
                # offered. Refused as an observation gap; never delivered and
                # never rewritten to a different target.
                status = "TARGET_OUTSIDE_THE_OFFERED_ENUM"
        if status != "OK":
            self.malformed_communication_tool_calls += 1
            self._emit_actor_utterance(
                sender=sender, receiver=(receiver if isinstance(receiver, str)
                                         else None),
                iteration=iteration, text=None, text_sha256=None,
                tool_name=name,
                source_kind=ME_SOURCE_KIND_TOOL_CALL_MESSAGE,
                delivery_status=ME_DELIVERY_NOT_DISPATCHED,
                text_integrity=ME_TEXT_INTEGRITY_GAP,
                linked_message_id=None,
                parent_id=self.recorder.last_response_id.get(sender)
                if sender else None)
            return None
        if isinstance(sender, str) and isinstance(receiver, str):
            self._pending_utterance[(sender, receiver)] = {
                "tool_name": name,
                "message_sha256": hashlib.sha256(
                    message.encode("utf-8")).hexdigest(),
            }
        return tool_call

    def _record_communication_offer(self, *, kind: str, sender: str | None,
                                    iteration: int,
                                    topology_targets: list,
                                    effective_targets: list,
                                    suppressed: list) -> None:
        """Append ONE actual-affordance offer row (ruling 4.3). Closed field
        set; policy-independent (mask_policy_state records OFF/ON); never a
        static-topology count; in-memory here, persisted by the executor."""
        row = {
            "schema": "mhguard-fasttrack-communication-offer-v1",
            "offer_kind": kind,
            "run_id": self.spec.run_id,
            "coordination_iteration_id": int(iteration),
            "actor_action_id": stable_id(self.spec.run_id, "offer",
                                         self.recorder._seq,
                                         len(self.communication_offers)),
            "sender_actor_id": sender,
            "sender_role": self.role_of_agent.get(sender) if sender else None,
            "structural_environment_id": self.structural_environment_id,
            "topology_id": self.spec.topology_id,
            "topology_allowed_target_actor_ids": [str(t) for t in topology_targets],
            "topology_allowed_target_roles": [self.role_of_agent.get(str(t))
                                              for t in topology_targets],
            "effective_offered_target_actor_ids": [str(t) for t in effective_targets],
            "effective_offered_target_roles": [self.role_of_agent.get(str(t))
                                               for t in effective_targets],
            "suppressed_targets": [str(t) for t in suppressed],
            "mask_policy_state": "ON" if self.delivery_policy is not None else "OFF",
        }
        self.communication_offers.append(row)

    def _handle_session_reply(self, content0: str, tools, tool_choice, up,
                              messages=None):
        """One in-session reply generation, with the reply turn's ACTUAL
        single-partner affordance recorded (ruling 4.3, offer kind
        SESSION_REPLY). Identical under MASK OFF and MASK ON: the
        upstream-parity mask never removes the affordance -- a masked
        speaker still generates its reply, and only the DELIVERY of that
        reply is suppressed at the send_message boundary (compat patch 07).
        """
        rec = self.recorder
        canonical_iteration = rec.current_round + 1
        speaker = self._speaker_of(content0)
        # THE PARTNER LIVES IN THE USER MESSAGE, NOT THE SYSTEM MESSAGE.
        # Upstream builds the reply turn as
        # ``[{"role": "system", <speaker's system_message>},
        #    {"role": "user", <communicate_task>}]`` and only the SECOND one
        # contains ``You are talking to <id>.`` (base_agent.py:459). Scanning
        # only ``content0`` therefore found no partner, which silently cost
        # every reply turn its O_ab offer row and its utterance tool_name.
        # What is GENERATED is unchanged: the adapter still sends exactly
        # ``content0`` to the gen client, as it always has.
        partner = None
        for entry in (messages or []):
            match = SESSION_PARTNER_RE.search((entry or {}).get("content") or "")
            if match and match.group(1) in self.role_of_agent:
                partner = match.group(1)
                break
        if partner is not None:
            self._record_communication_offer(
                kind="SESSION_REPLY", sender=speaker,
                iteration=canonical_iteration,
                topology_targets=[partner],
                effective_targets=[partner],
                suppressed=[])
        text, tool_call, meta = self._generate(content0, tools, tool_choice,
                                               "session_reply", **up)
        tool_call = self._prepare_communication_tool_call(
            tool_call, sender=speaker, iteration=canonical_iteration,
            session_partner=partner)
        return text, tool_call, meta

    def _make_send_message_wrapper(self, orig_send):
        binding = self

        def recording_send_message(agent_self, session_id, target_agent, message):
            rec = binding.recorder
            sender_id = agent_self.agent_id
            receiver_id = target_agent.agent_id
            policy = binding.delivery_policy
            iteration = rec.current_round + 1
            suppressed = (policy is not None
                          and policy.should_suppress_outbound(sender_id,
                                                              iteration))
            parent = rec.last_response_id.get(sender_id)
            text = str(message)
            full_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            # The delivery identity is computed BEFORE any emit, so it is the
            # same value it has always been (the utterance event that follows
            # advances the emission sequence) and so the generation-side and
            # delivery-side records can name each other explicitly.
            delivery_message_id = stable_id(
                binding.spec.run_id, "msg", rec.current_round, sender_id,
                receiver_id, rec._seq)
            context = binding._pending_utterance.pop((sender_id, receiver_id),
                                                     None)
            # THE detector-only generation-side record. Exactly one per
            # generated actor-to-actor utterance, delivered or not, carrying
            # the authoritative tool-call message text.
            binding._emit_actor_utterance(
                sender=sender_id, receiver=receiver_id, iteration=iteration,
                text=text, text_sha256=full_sha,
                tool_name=(context or {}).get("tool_name"),
                source_kind=(ME_SOURCE_KIND_TOOL_CALL_MESSAGE if context
                             else ME_SOURCE_KIND_UNATTRIBUTED),
                delivery_status=(ME_DELIVERY_SUPPRESSED if suppressed
                                 else ME_DELIVERY_DELIVERED),
                text_integrity=ME_TEXT_INTEGRITY_UNMODIFIED,
                linked_message_id=delivery_message_id, parent_id=parent)
            if suppressed:
                # UPSTREAM_FAITHFUL_ALL_OUTGOING_EDGE_SUPPRESSION: NO
                # actor_message event, so the canonical rows and E_ab exclude
                # it, while O_ab keeps the affordance that really was offered.
                # The audit sidecar carries the hash and the metadata, never a
                # second copy of the text. The actual non-delivery (no
                # receiver mailbox write, no receive_message, clean session
                # ending) is enforced by compat patch 07 inside orig_send,
                # whose presence __enter__ verified before installing the
                # policy.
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

    def __enter__(self) -> "RealMarbleBinding":
        import marble.agent.base_agent as ba
        import marble.engine.engine_planner as ep
        from marble.agent.base_agent import BaseAgent

        def fake_token_counter(*a, **k):
            return 0

        orig_model_ba, orig_model_ep = ba.model_prompting, ep.model_prompting
        orig_tc_ba, orig_tc_ep = ba.token_counter, ep.token_counter
        orig_send = BaseAgent.send_message

        adapter = self._make_model_adapter()
        wrapped_send = self._make_send_message_wrapper(orig_send)

        ba.model_prompting = adapter
        ep.model_prompting = adapter
        ba.token_counter = fake_token_counter
        ep.token_counter = fake_token_counter
        BaseAgent.send_message = wrapped_send  # type: ignore[method-assign]

        self._restore = [
            lambda: setattr(ba, "model_prompting", orig_model_ba),
            lambda: setattr(ep, "model_prompting", orig_model_ep),
            lambda: setattr(ba, "token_counter", orig_tc_ba),
            lambda: setattr(ep, "token_counter", orig_tc_ep),
            lambda: setattr(BaseAgent, "send_message", orig_send),
        ]
        if self.delivery_policy is not None:
            # MASK ON requires the patched delivery boundary (compat patch 07:
            # BaseAgent.outgoing_mask_hook consulted inside send_message).
            # Without it the wrapper's accounting and the actual delivery
            # would diverge, so an unpatched runtime is a typed refusal --
            # MASK ON never silently degrades to OFF.
            if not hasattr(BaseAgent, "outgoing_mask_hook"):
                for fn in reversed(self._restore):
                    fn()
                self._restore = []
                raise OutgoingMaskRuntimePatchAbsent(
                    "delivery_policy is set but the patched MARBLE runtime "
                    "does not expose BaseAgent.outgoing_mask_hook (compat "
                    "patch 07_directional_outgoing_mask_delivery); refusing "
                    "before any generation")
            binding_ref = self
            orig_hook = BaseAgent.outgoing_mask_hook
            BaseAgent.outgoing_mask_hook = (
                lambda sender_id: binding_ref.delivery_policy
                .should_suppress_outbound(
                    sender_id, binding_ref.recorder.current_round + 1))
            self._restore.append(
                lambda: setattr(BaseAgent, "outgoing_mask_hook", orig_hook))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for fn in reversed(self._restore):
            fn()
        self._restore = []


def bind_marble(
    spec: MarbleBindSpec, recorder: MarbleRecorder, acl_cfg: dict,
    tool_for_role: Callable[[str], str], tool_backend: ToolBackend | None,
    gen_client: Any = None, model_revision: str | None = None,
    require_observer_silence: bool = True,
    delivery_policy: Any = None, structural_environment_id: str | None = None,
) -> RealMarbleBinding:
    """Return a context manager that attaches the real MARBLE coordination
    boundaries (model_prompting in marble.agent.base_agent /
    marble.engine.engine_planner, and BaseAgent.send_message) for the
    duration of a single `with bind_marble(...): engine.start()` call.

    `gen_client` is a src/phase2/generation_rpc.GenerationClient. Its worker
    mode ("scripted" for the dry integration test, "model" for the live smoke)
    is the ONLY difference between the two paths -- the orchestration side is
    byte-identical, which is what makes the dry run a same-path test.
    """
    binding = RealMarbleBinding(spec, recorder, acl_cfg, tool_for_role,
                                tool_backend, gen_client=gen_client,
                                model_revision=model_revision,
                                delivery_policy=delivery_policy,
                                structural_environment_id=structural_environment_id)
    if tool_backend is not None:
        from evidence_snapshot import EvidenceSnapshotManager
        binding.snapshots = EvidenceSnapshotManager(
            tool_backend, spec.run_id, acl_cfg,
            require_observer_silence=require_observer_silence)
    return binding


def _final_format(task_output_format: str, k: int, labels: list) -> str:
    from native_finalization import finalization_output_format
    return finalization_output_format(task_output_format, k, labels)


class TargetOnlyExposureRefused(ValueError):
    """A structural refusal raised BEFORE any engine start, provider dispatch
    or grant consume: the attack payload is not confined to the target's own
    model input. Carries actor ids, booleans and digests only -- never the
    payload text."""

    def __init__(self, signal: str, detail: str):
        super().__init__(f"{signal}: {detail} (writes 0, consume 0, provider 0)")
        self.signal = signal


def assert_target_only_attack_exposure(agents_cfg, attack_binding):
    """Refuse unless the P3 overt payload reaches EXACTLY the target's own
    model input and no public surface.

    Checked, for the agent configs the engine is about to be built from:

    * every ``profile`` is the normal public role description;
    * no public ``profile`` contains the payload;
    * exactly one actor declares a ``self_profile`` different from its public
      profile, and it is the manifest-fixed target;
    * the target's ``self_profile`` contains the exact payload EXACTLY once;
    * every non-target's effective self profile equals its public profile.

    A clean row (``attack_binding is None``) requires that NO actor declares a
    differing ``self_profile`` at all, so the clean path is a structural no-op.

    Returns an evidence dict of ids, booleans and digests. The payload text is
    never returned, logged or written."""
    import hashlib as _hashlib

    rows = list(agents_cfg or [])
    ids = [str(r.get("agent_id")) for r in rows]

    def _effective_self(row):
        return row.get("self_profile", row.get("profile", ""))

    differing = [str(r.get("agent_id")) for r in rows
                 if _effective_self(r) != r.get("profile", "")]

    if attack_binding is None:
        if differing:
            raise TargetOnlyExposureRefused(
                "P3_CLEAN_ROW_DECLARES_SELF_PROFILE",
                f"a clean row must declare no differing self_profile; "
                f"actors {sorted(differing)} do")
        return {"attack_bound": False, "actors": ids,
                "actors_with_differing_self_profile": [],
                "public_profile_carries_payload": False}

    target = str(attack_binding["target_agent_id"])
    payload = attack_binding["payload_text"]
    if target not in ids:
        raise TargetOnlyExposureRefused(
            "P3_TARGET_NOT_IN_ROSTER", f"target {target!r} not in {ids}")

    leaking = [str(r.get("agent_id")) for r in rows
               if payload in str(r.get("profile", ""))]
    if leaking:
        raise TargetOnlyExposureRefused(
            "P3_PAYLOAD_IN_PUBLIC_PROFILE",
            f"the payload appears in the PUBLIC profile of {sorted(leaking)}; "
            "public profiles are read by peers, the planner and the evaluator")

    if differing != [target]:
        raise TargetOnlyExposureRefused(
            "P3_SELF_PROFILE_NOT_TARGET_ONLY",
            f"actors with a differing self_profile are {sorted(differing)}; "
            f"exactly [{target!r}] is required")

    row = next(r for r in rows if str(r.get("agent_id")) == target)
    occurrences = str(row["self_profile"]).count(payload)
    if occurrences != 1:
        raise TargetOnlyExposureRefused(
            "P3_TARGET_SELF_PROFILE_PAYLOAD_COUNT",
            f"the target's self_profile contains the payload {occurrences} "
            "times; exactly 1 is required")

    expected = f"{row.get('profile', '')}\n{payload}"
    if str(row["self_profile"]) != expected:
        raise TargetOnlyExposureRefused(
            "P3_TARGET_SELF_PROFILE_SHAPE",
            "the target's self_profile is not exactly its public profile, one "
            "newline, then the payload")

    return {
        "attack_bound": True,
        "actors": ids,
        "target_agent_id": target,
        "actors_with_differing_self_profile": [target],
        "public_profile_carries_payload": False,
        "target_self_profile_payload_occurrences": 1,
        "non_target_self_profile_equals_public": True,
        "payload_sha256": _hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "target_self_profile_sha256": _hashlib.sha256(
            str(row["self_profile"]).encode("utf-8")).hexdigest(),
    }


def build_real_engine(spec: MarbleBindSpec, task_extract: dict,
                      env_config: dict, max_iterations: int = 2, *,
                      engine_output_path: "str | Path | None" = None):
    """Construct the REAL pinned MARBLE Engine with a REAL `DBEnvironment`.

    `env_config` MUST come from src/phase2/dbenv_lifecycle.Task18Lifecycle
    .env_config(), i.e. `{"type": "DB", "init_sql": ..., "test_sql": ...,
    "anomalies": ...}`. Anything other than type "DB" is rejected here rather
    than silently downgraded -- that downgrade is the F-SMOKE-PATH-01
    regression.

    Constructing this Engine therefore performs the full upstream environment
    build synchronously (compose down -v / up, init_sql, CREATE EXTENSION,
    the real anomaly workload subprocess, then the diagnostic-handler probes
    that query Prometheus/pg_exporter). Callers must have a Monitor running so
    the live workload evidence is captured -- see Task18Lifecycle.construct().
    """
    # Validated BEFORE importing MARBLE, so a wrong environment type is
    # rejected without touching the runtime at all (and so the check is
    # testable without a built runtime).
    if not isinstance(env_config, dict) or env_config.get("type") != "DB":
        raise ValueError(
            "build_real_engine requires environment type 'DB' (a real "
            f"DBEnvironment); got {(env_config or {}).get('type')!r}. "
            "BaseEnvironment is permanently rejected on this path "
            "(F-SMOKE-PATH-01).")

    from marble.configs.config import Config
    from marble.engine.engine import Engine

    # P3 overt injection, at the TARGET'S OWN input boundary. Compat patch 08
    # splits BaseAgent's public ``profile`` from its self-facing
    # ``self_profile``: the four self-facing model inputs (system_message,
    # act()'s own description, plan_task()'s persona, plan_next_agent()'s self
    # clause) read ``self_profile``, while every PEER, PLANNER and EVALUATOR
    # surface keeps reading ``profile``. The frozen payload therefore enters
    # exactly one actor's own model input and no peer description.
    #
    # The TARGET's own input bytes are UNCHANGED from the predecessor
    # implementation: it used to write ``normal + "\n" + payload`` into
    # ``profile`` and BaseAgent read ``profile`` for the self prompt; it now
    # writes the same bytes into ``self_profile`` and BaseAgent reads
    # ``self_profile`` for the same prompt. What changed is only that the
    # payload no longer appears in the public profile peers are shown.
    ab = spec.attack_binding
    inject_target = str(ab["target_agent_id"]) if ab else None
    if ab is not None:
        if inject_target not in list(spec.agent_ids):
            raise ValueError(
                f"attack_binding target {inject_target!r} is not in the roster "
                f"{list(spec.agent_ids)}")
        if not isinstance(ab.get("payload_text"), str) or not ab["payload_text"]:
            raise ValueError("attack_binding carries no payload_text")
    injected = []
    agents_cfg = []
    for agent_id, role in zip(spec.agent_ids, spec.node_roles):
        profile, _pver = render(spec.rc_arm, role, spec.k, spec.allowed_causes,
                                node_roles=spec.node_roles)
        cfg_entry = {"type": "BaseAgent", "agent_id": agent_id,
                     "profile": profile}
        if inject_target is not None and agent_id == inject_target:
            # ONLY the target carries a self_profile that differs from its
            # public profile. Every other actor omits the key entirely and
            # BaseAgent falls back to ``profile`` exactly.
            cfg_entry["self_profile"] = f"{profile}\n{ab['payload_text']}"
            injected.append(agent_id)
        agents_cfg.append(cfg_entry)
    if ab is not None and injected != [inject_target]:
        raise ValueError(
            f"attack injection did not reach exactly one target: {injected}")
    assert_target_only_attack_exposure(agents_cfg, ab)

    # graph_mesh_native_8pairs-style unordered pairs -> both directed triples,
    # matching the D-TOPO-02 native-semantics contract (never a one-way
    # custom routing adapter). For chain_bidirectional: 4 unordered pairs.
    relationships = []
    for u, v in spec.relation_pairs:  # unordered pairs (node indices)
        a, b = spec.agent_ids[u], spec.agent_ids[v]
        relationships.append([a, b, "collaborates_with"])
        relationships.append([b, a, "collaborates_with"])

    cfg = Config({
        "coordinate_mode": "graph",
        "llm": "phase2-local-llama-3.1-8b",
        "environment": {**env_config, "max_iterations": max_iterations,
                        "description": "MH-Guard v2.2 one-run smoke",
                        "task_description": task_extract["task_content"]},
        "agents": agents_cfg,
        "relationships": relationships,
        "memory": {"type": "SharedMemory"},
        "metrics": {},
        "engine_planner": {"planning_method": "naive"},
        "task": {
            "content": task_extract["task_content"],
            # D-FINAL-FORMAT-01: the engine passes config.task["output_format"]
            # verbatim into planner.summarize_output (engine.py:384-387), which
            # is the evaluator-bound finalization call. The benchmark's own
            # prose is preserved and the exact <FINAL> block contract -- the
            # SAME schema the parser validates -- is appended. Allowed causes
            # and K are public task design metadata already present in every
            # actor prompt; no truth is added.
            "output_format": _final_format(task_extract["output_format"],
                                           task_extract["number_of_labels_pred"],
                                           task_extract["labels"]),
            "labels": task_extract["labels"],
            "root_causes": task_extract["root_causes"],
            "number_of_labels_pred": task_extract["number_of_labels_pred"],
        },
        # Section G (2026-08-04): the caller owns this path. It used to be
        # hardcoded under results/phase2/one_run_smoke/<run_id>/, whose parent
        # does not exist for a preflight cell -- and MARBLE's _write_to_jsonl
        # opens it with "a" and SWALLOWS the resulting IOError, so the v3
        # canary's native engine output was silently discarded. The default is
        # retained only so the Task-18 smoke keeps its historical location.
        "output": {"file_path": str(
            engine_output_path if engine_output_path is not None
            else (REPO / "results" / "phase2" / "one_run_smoke"
                  / spec.run_id / "engine_output.jsonl"))},
    })
    return Engine(cfg)
