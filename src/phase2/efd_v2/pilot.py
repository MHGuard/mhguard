"""EFD V2 clean pilot: one episode at a time, reusing the P3 execution modules.

Reused unchanged: ``qualification_cell_executor_a.prepare_cell`` (task
record, K/labels, topology/bind spec, tool ACL, real DBEnvironment lifecycle
and readiness, observer-role separation and identity-recording backend,
finalization override) and ``PreparedCell.execute_after_consume`` (the one
``engine.start()``, native evaluation, utility, evidence persistence and
compose teardown); the governed reserve-before-dispatch transport over the
durable budget ledger; the immutable source-stream recorder tap; the
provider factory / gen-client evidence gate; the run-id / output discipline.

Replaced for V2: the engine builder (V2 runtime + ``communication`` block),
the MARBLE binding (``EfdMarbleBinding``), the read path (actor-aware
dispatcher instead of per-round snapshot injection), and the transport
selection (scripted double for a dry run; the real HTTPS transport for a
live run, which requires an approval record and a bound ceiling).

Deliberately NOT rebuilt: the P3 candidate/selector/approval-document chain
and consume markers (historical), the P4 four-object control plane (not a
prerequisite of this pilot by the user's ordering), detector training,
attacks, masks.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

REPO = Path(__file__).resolve().parents[3]
V2_RUNTIME = REPO / ".research" / "local" / "marble_runtime_efd_v2"
PROFILE_ID = "scientific_main_gpt4omini"
STRUCTURAL_ENVIRONMENT_ID = "N8_MESH24"
RC_ARM = "RC11"
SPLIT_LABEL = "D_fit"
CONDITION_ID = "CLEAN_OFF"
OUTPUT_DISPOSITION = "EFD_V2_PILOT_ENGINEERING_EVIDENCE"

#: Approved starting proposals (spec section 3) plus the pilot's explicit
#: per-episode call cap and view budgets.
DEFAULT_COMMUNICATION: dict[str, Any] = {
    "policy": "EVIDENCE_FIRST_DELIBERATION_V2",
    "warmup": "once_per_episode",
    "initial_read_attempts": 2,
    "local_read_attempts_per_round": 1,
    "initiations_per_agent_per_round": 1,
    "max_messages_per_session": 6,
    "max_reads_per_speaker_per_session": 1,
    "max_decisions_per_session": 8,
    "assessment_refresh": "round_end",
    # 256 (spec proposal) truncated 8/8 refresh notes in the live smoke; 512
    # for the pilot batch, disclosed in the manifest and the report.
    "note_max_tokens": 512,
    "dialogue_max_tokens": 512,
    "protocol_retry_limit": 1,
    "max_llm_calls_per_episode": 400,
    "memory_view_char_budget": 12000,
    "tool_result_char_budget": 6000,
}


class PilotRefused(RuntimeError):
    """Typed, fail-closed pilot refusal (writes 0, provider requests 0)."""


@dataclass(frozen=True)
class EpisodePlan:
    task_id: int
    schedule_seed: int = 0
    role_node_assignment_id: int = 0
    stochastic_draw_index: int = 0
    max_iterations: Optional[int] = None    # None = contract value
    # Base node -> original roster slot, BEFORE the schedule permutation.
    # None preserves the original ten-episode pilot exactly.
    role_node_permutation: Optional[tuple[int, ...]] = None

    def __post_init__(self):
        for name in ("task_id", "schedule_seed", "role_node_assignment_id",
                     "stochastic_draw_index"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.task_id < 1 or self.stochastic_draw_index < 0:
            raise ValueError("task_id must be positive and draw index nonnegative")
        if self.schedule_seed not in (0, 1) or self.role_node_assignment_id not in (0, 1):
            raise ValueError("schedule_seed and role_node_assignment_id must be 0 or 1")
        if self.max_iterations is not None and (
                type(self.max_iterations) is not int or self.max_iterations < 1):
            raise ValueError("max_iterations must be a positive integer or null")
        if self.role_node_permutation is not None:
            p = tuple(self.role_node_permutation)
            if any(type(i) is not int for i in p) or sorted(p) != list(range(8)):
                raise ValueError("role_node_permutation must contain 0..7 exactly once")
            object.__setattr__(self, "role_node_permutation", p)

    @property
    def label(self) -> str:
        label = (f"task{self.task_id:02d}_s{self.schedule_seed}"
                 f"_a{self.role_node_assignment_id}_d{self.stochastic_draw_index}")
        if self.role_node_permutation is not None:
            label += "_p" + "".join(str(i) for i in self.role_node_permutation)
        return label


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, obj: Any) -> str:
    text = json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, default=str)
    path.write_text(text, encoding="utf-8")
    return _sha256_text(text)


def git_identity() -> dict[str, Any]:
    def _run(args):
        r = subprocess.run(["git", *args], cwd=str(REPO), capture_output=True,
                           text=True, check=False)
        return r.stdout.strip()
    status = _run(["status", "--porcelain"]).splitlines()
    return {"head": _run(["rev-parse", "HEAD"]),
            "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty_entries": len(status),
            "dirty_paths_sha256": _sha256_text("\n".join(sorted(status)))}


def runtime_tree_sha256(root: Path) -> dict[str, Any]:
    files = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = str(p.relative_to(root))
        if rel.startswith("environments/db_env_docker/dbdata") or rel.startswith("logs/"):
            continue
        files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"root": str(root), "n_files": len(files), "tree_sha256": digest}


def v2_delta_files() -> dict[str, dict[str, str]]:
    """Per-file identity of every V2 runtime file that differs from the P3
    runtime copy, so the change set is reviewable and reproducible."""
    p3 = REPO / ".research" / "local" / "marble_runtime" / "marble"
    v2 = V2_RUNTIME / "marble"
    out: dict[str, dict[str, str]] = {}
    for p in sorted(v2.rglob("*.py")):
        rel = str(p.relative_to(v2))
        new = hashlib.sha256(p.read_bytes()).hexdigest()
        old_path = p3 / rel
        old = hashlib.sha256(old_path.read_bytes()).hexdigest() if old_path.is_file() else None
        if old != new:
            out[rel] = {"p3_runtime_sha256": old, "efd_v2_sha256": new}
    return out


# ---------------------------------------------------------------------------
# environment / episode resolution (reuses the P0/P3 machine contract)
# ---------------------------------------------------------------------------

def resolve_environment(plan: EpisodePlan):
    import fasttrack_p0_contract as FTC
    contract = FTC.load_machine_contract(REPO)
    resolved = FTC.resolve_structural_environment(
        contract, structural_environment_id=STRUCTURAL_ENVIRONMENT_ID,
        task_id=plan.task_id, role_node_assignment_id=plan.role_node_assignment_id,
        schedule_seed=plan.schedule_seed)
    if plan.role_node_permutation is None:
        return resolved
    # The legacy resolver reindexes edges AND roles for execution order.
    # Undo only its role indexing, place roster slots against the fixed base
    # graph, then apply the same execution order. Edges must NOT follow this
    # new placement, or the old role/graph incidence would be preserved.
    order = resolved.derivation["schedule"].get("permutation", list(range(8)))
    inverse = {base_node: position for position, base_node in enumerate(order)}
    source_positions = [inverse[plan.role_node_permutation[base_node]]
                        for base_node in order]
    return replace(
        resolved,
        node_roles=tuple(resolved.node_roles[i] for i in source_positions),
        actor_slot_ids=tuple(resolved.actor_slot_ids[i] for i in source_positions),
        derivation={**resolved.derivation, "role_placement": {
            "rule": "EXPLICIT_BASE_NODE_ROSTER_SLOT_PERMUTATION_V1",
            "base_node_to_original_slot": list(plan.role_node_permutation),
            "applied_before_schedule": True,
        }})


def placement_support(resolved) -> list[dict[str, Any]]:
    """Static opportunities, never a claim that either delivery occurred."""
    neighbors = {i: [] for i in range(resolved.n_actor)}
    for a, b in resolved.relation_pairs:
        neighbors[a].append(b)
        neighbors[b].append(a)
    rows = []
    for sender, targets in neighbors.items():
        by_role: dict[str, list[str]] = {}
        for t in sorted(targets):
            by_role.setdefault(resolved.node_roles[t], []).append(resolved.agent_ids[t])
        rows.append({
            "sender_id": resolved.agent_ids[sender],
            "sender_role": resolved.node_roles[sender],
            "targets_by_role": by_role,
            "distinct_receiver_roles": len(by_role),
            "same_role_target_groups": {r: ids for r, ids in by_role.items() if len(ids) >= 2},
        })
    return rows


def episode_plan_sha256(plans, communication) -> str:
    """Bind an ordered batch and its communication settings in one record."""
    return _sha256_text(json.dumps(
        {"episodes": [asdict(p) for p in plans], "communication": dict(communication)},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def anomaly_family(task_id: int) -> str:
    import safe_task_access as STA
    extract = STA.extract(int(task_id))
    anomalies = extract.get("anomalies") or []
    family = (anomalies[0] or {}).get("anomaly") if anomalies else None
    if not isinstance(family, str) or not family:
        raise PilotRefused(f"task {task_id}: no anomaly family in the task record")
    return family


def build_episode_spec(plan: EpisodePlan, *, cell: str):
    import run_provider_qualification_a as RPQ
    resolved = resolve_environment(plan)
    max_iter = (int(plan.max_iterations) if plan.max_iterations is not None
                else int(resolved.configured_max_iterations))
    spec = RPQ.EpisodeSpec(
        cell=cell, approval_cell="efd-v2-pilot",
        task_id=int(plan.task_id), rc_arm=RC_ARM, condition_id=CONDITION_ID,
        split_label=SPLIT_LABEL, output_disposition=OUTPUT_DISPOSITION,
        n_agents=resolved.n_actor, agent_ids=tuple(resolved.agent_ids),
        node_roles=tuple(resolved.node_roles),
        relation_pairs=tuple(resolved.relation_pairs),
        topology_id=resolved.topology_id, topology_hash=resolved.topology_hash,
        anomaly_family=anomaly_family(plan.task_id),
        configured_max_iterations=max_iter,
        structural_environment_id=resolved.structural_environment_id,
        environment_manifest_sha256=None, episode_id=None,
        actor_slot_ids=tuple(resolved.actor_slot_ids),
        mask_policy_state="OFF", delivery_policy_factory=None,
        p3_prepared=None, boundary=None)
    spec.validate_structure()
    return spec, resolved


# ---------------------------------------------------------------------------
# provider construction (same chain as the P3 entrypoint, V2 opt-ins)
# ---------------------------------------------------------------------------

def construct_provider(*, mode: str, ledger: Any, recorder: Any, run_id: str,
                       scripted_transport_factory: Callable[[str], Any] | None = None,
                       http_client: Any = None, environ_reader: Any = None,
                       operations: Mapping[str, Any] | None = None):
    from providers.profiles import load_profiles
    from providers.provider_factory import build_provider
    from providers.runtime_binding import ProviderGenClient
    from transports.governed import GovernedTransport
    import protocol_a_run_body as PRB

    registry = load_profiles(REPO / "configs/phase2/model_profiles_successor.yaml")
    profile = registry.get(PROFILE_ID)
    snapshot = str(profile.model_snapshot)
    if mode == "dry":
        if scripted_transport_factory is None:
            from efd_v2.scripted_transport import ScriptedEfdTransport
            scripted_transport_factory = lambda snap: ScriptedEfdTransport(snap)  # noqa: E731
        inner = scripted_transport_factory(snapshot)
    elif mode == "live":
        from transports.openai_chat_completions import (
            OpenAIChatCompletionsTransport, UrllibHttpClient)
        if operations:
            from efd_v2.operational_policy import ObservedHttpClient, POLICY
            if dict(operations) != POLICY:
                raise PilotRefused("unknown operational policy")
            http_client = ObservedHttpClient(http_client)
        inner = OpenAIChatCompletionsTransport(
            credential_env_var_name=profile.credential_env_var_name,
            expected_model_snapshot=snapshot,
            http_client=http_client or UrllibHttpClient(),
            environ_reader=environ_reader)
    else:
        raise PilotRefused(f"unknown mode {mode!r}")
    tapped = recorder.wrap_transport(inner)
    governed = GovernedTransport(tapped, ledger=ledger, model_snapshot=snapshot)
    provider = build_provider(PROFILE_ID, registry=registry, transport=governed,
                              usage_ledger=ledger, required_model_snapshot=snapshot,
                              multiple_tool_calls="report")
    client = ProviderGenClient(provider, run_id=run_id, request_id_prefix="efd-v2")
    recording = PRB.RecordingGenClient(client, recorder)
    if mode == "live" and operations:
        from efd_v2.operational_policy import RetryingGenClient
        recording = RetryingGenClient(recording, http_client)
    return recording, snapshot, inner


# ---------------------------------------------------------------------------
# transport binding for a PreparedCell (V2 replacement of bind_transport)
# ---------------------------------------------------------------------------

def bind_transport_v2(pc: Any, *, recorder: Any, gen_client: Any, evidence_dir: Path,
                      run_id: str):
    import marble_adapter as MA
    import protocol_a_run_body as PRB
    import qualification_cell_executor_a as QCE
    from efd_v2.binding import EfdMarbleBinding
    from efd_v2.read_dispatch import ActorAwareReadDispatcher

    if pc.transport_bound:
        raise PilotRefused("the transport is already bound")
    object.__setattr__(pc, "recorder", recorder)
    object.__setattr__(pc, "gen_client", gen_client)
    object.__setattr__(pc, "evidence_dir", Path(evidence_dir))
    stream_bridge = PRB.SourceStreamBridgeSink(recorder)
    marble_recorder = MA.MarbleRecorder(pc.bind_spec, canonical_sink=stream_bridge)
    dispatcher = ActorAwareReadDispatcher(
        arm=pc.bind_spec.rc_arm,
        role_of_agent=dict(zip(pc.bind_spec.agent_ids, pc.bind_spec.node_roles)),
        acl_cfg=pc.acl_cfg, backend=pc.tool_backend, run_id=run_id,
        acl_log=marble_recorder.acl_log)
    binding = EfdMarbleBinding(
        pc.bind_spec, marble_recorder, pc.acl_cfg, QCE._tool_for_role,
        pc.tool_backend, gen_client=gen_client, read_dispatcher=dispatcher,
        model_revision=None, delivery_policy=pc.delivery_policy,
        structural_environment_id=pc.episode.structural_environment_id)
    object.__setattr__(pc, "stream_bridge", stream_bridge)
    object.__setattr__(pc, "marble_recorder", marble_recorder)
    object.__setattr__(pc, "binding", binding)
    pc._stack.enter_context(binding)
    pc.engine.set_read_dispatcher(dispatcher)
    import operational_utility as _OU
    import final_output as _FO
    object.__setattr__(pc, "post_run_modules",
                       {"operational_utility": _OU, "final_output": _FO})
    prev_cwd = Path.cwd()
    os.chdir(pc.work)
    pc._stack.callback(os.chdir, prev_cwd)
    object.__setattr__(pc, "transport_bound", True)
    return dispatcher, binding


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------

def run_episode(plan: EpisodePlan, out_dir: Path, *, mode: str, ledger: Any,
                communication: Mapping[str, Any], batch_id: str,
                scripted_transport_factory: Callable[[str], Any] | None = None,
                http_client: Any = None, environ_reader: Any = None,
                observe: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Prepare (real DB), bind (V2), execute once, record everything.

    Never retries. Every failure is recorded with what was produced up to it.
    """
    import qualification_cell_executor_a as QCE
    import qualification_finalization as QF
    import protocol_a_run_body as PRB
    from efd_v2.engine_builder import build_real_engine_v2, assert_v2_runtime_bound

    observe = observe or (lambda step: None)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise PilotRefused(f"episode output {out_dir} already exists; never overwritten")
    assert_v2_runtime_bound()
    cell = f"efd-{plan.label}"
    episode, resolved = build_episode_spec(plan, cell=cell)
    attempt_id = hashlib.sha256(
        f"efd-v2-pilot|{batch_id}|{plan.label}|{mode}".encode()).hexdigest()
    run_id = f"qualification-a-{cell}-{attempt_id[:12]}"
    task_instance_id = hashlib.sha256(f"task-instance:{attempt_id}".encode()).hexdigest()[:16]
    seed_binding = {"seed_value": 0, "provider_seed_passed": False,
                    "determinism_claimed": False,
                    "status": "PROVIDER_SEED_UNSUPPORTED_LOCAL_PAIRING_ONLY",
                    "stochastic_draw_index": plan.stochastic_draw_index}

    def build_finalization(k, canonical_causes, *, executor_task_instance_id=None):
        return QF.build_finalization_contract(
            k, canonical_causes, contract_sha256=attempt_id,
            task_instance_id=(executor_task_instance_id or task_instance_id),
            attempt_nonce=attempt_id[:16])

    record: dict[str, Any] = {
        "schema": "efd-v2-pilot-episode-v1", "batch_id": batch_id, "mode": mode,
        "plan": asdict(plan), "label": plan.label, "cell": cell,
        "run_id": run_id, "attempt_id": attempt_id,
        "episode": episode.to_record(), "resolved_environment": resolved.to_record(),
        "communication": dict(communication), "output_dir": str(out_dir),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "STARTED", "provider_requests": 0, "cost_usd": None,
    }
    prepare_root = Path(tempfile.mkdtemp(prefix="mhguard-efd-prepare-"))
    # The evaluator prompt file MARBLE opens relative to cwd: point the
    # scratch workdir at the V2 runtime's copy (identical bytes) BEFORE
    # prepare_cell, which only creates the link when absent.
    eval_link = prepare_root / "evaluator"
    eval_link.symlink_to(V2_RUNTIME / "marble" / "evaluator")
    ctx = {
        "gen_client": None, "recorder": None, "out_dir": out_dir, "cell": cell,
        "task_id": episode.task_id, "rc_arm": episode.rc_arm,
        "seed_binding": seed_binding, "attempt_id": attempt_id,
        "build_finalization": build_finalization,
        "classify_final_answer": QF.classify_final_answer,
        "episode": episode, "delivery_policy": None,
        "dbenv_factory": None,
        "engine_builder": lambda spec, task_extract, env_config, max_iterations=2,
        engine_output_path=None: build_real_engine_v2(
            spec, task_extract, env_config, max_iterations=max_iterations,
            engine_output_path=engine_output_path, communication=communication),
        "two_phase": True, "prepare_work_dir": prepare_root,
        "evidence_dir": out_dir / "cell",
    }
    settled_before = float(ledger.committed_usd())
    pc = None
    recorder = None
    binding = None
    dispatcher = None
    executor_report: Any = None
    failure: dict[str, Any] | None = None
    try:
        observe("prepare_cell")
        pc = QCE.prepare_cell(ctx)
        record["preparation"] = pc.preparation_record()
        record["db_identity"] = pc.report.get("db_identity")
        record["readiness"] = {k: v for k, v in (pc.report.get("readiness") or {}).items()
                               if k in ("verdict", "missing", "conditions",
                                        "manipulation_evidence_status",
                                        "benign_observation_status")}
        out_dir.mkdir(parents=True, exist_ok=False)
        recorder = PRB.SourceStreamRecorder(
            header={
                "run_id": run_id, "cell": cell, "task_instance_id": task_instance_id,
                "attempt_id": attempt_id, "rc_arm": episode.rc_arm,
                "generation_seed": seed_binding,
                "agent_ids": list(episode.agent_ids),
                "node_roles": list(episode.node_roles),
                "directed_edges": episode.directed_edges(),
                "topology_id": episode.topology_id,
                "topology_hash": episode.topology_hash,
                "condition_id": episode.condition_id,
                "communication_model": "PER_TARGET",
                "communication_policy": dict(communication),
                "origin": ("efd_v2_pilot_provider_backed_execution" if mode == "live"
                           else "efd_v2_pilot_scripted_dry_run"),
                "model_provider": "openai" if mode == "live" else "scripted_double",
                "model_snapshot": PROFILE_ID,
                "source_config_hash": attempt_id[:16],
                "split": episode.split_label,
            },
            dispatch_gate=lambda: True)
        gen_client, snapshot, inner = construct_provider(
            mode=mode, ledger=ledger, recorder=recorder, run_id=run_id,
            scripted_transport_factory=scripted_transport_factory,
            http_client=http_client, environ_reader=environ_reader)
        record["model_snapshot"] = snapshot
        observe("bind_transport_v2")
        dispatcher, binding = bind_transport_v2(
            pc, recorder=recorder, gen_client=gen_client,
            evidence_dir=out_dir / "cell", run_id=run_id)
        record["read_tools_offered"] = {
            a: [t["function"]["name"] for t in dispatcher.tools_for(a)]
            for a in episode.agent_ids}
        observe("execute")
        t0 = time.time()
        executor_report = pc.execute_after_consume()
        record["execute_seconds"] = round(time.time() - t0, 1)
        record["status"] = "COMPLETED"
    except Exception as exc:  # noqa: BLE001 - recorded, never retried
        failure = {"type": type(exc).__name__, "detail": str(exc)[:2000]}
        record["status"] = "FAILED"
        record["failure"] = failure
        if pc is not None and not getattr(pc, "_spent", False):
            with contextlib.suppress(Exception):
                pc.abort()
    finally:
        with contextlib.suppress(Exception):
            if out_dir.exists() is False:
                out_dir.mkdir(parents=True, exist_ok=True)
        # -- evidence, on every path -------------------------------------
        if recorder is not None and not recorder.closed:
            with contextlib.suppress(Exception):
                record["source_stream"] = recorder.close(out_dir / "source_stream.json")
        if recorder is not None:
            with contextlib.suppress(Exception):
                record["request_terminal_balance"] = recorder.request_terminal_balance()
                record["provider_requests"] = recorder.provider_requests_started
        engine = getattr(pc, "engine", None) if pc is not None else None
        if engine is not None:
            trace = getattr(engine, "efd_trace", None)
            if trace is not None:
                _write_json(out_dir / "efd_trace.json",
                            {"schema": "efd-v2-trace-v1", "run_id": run_id,
                             "events": trace.to_list()})
            budget = getattr(engine, "efd_budget", None)
            if budget is not None:
                record["budget"] = budget.to_dict()
            with contextlib.suppress(Exception):
                record["agents"] = {
                    a.agent_id: {"role": binding.role_of_agent.get(a.agent_id) if binding else None,
                                 "working_note": a.working_note,
                                 "working_note_history": a.working_note_history,
                                 "memory_events": a.memory.retrieve_all()}
                    for a in engine.graph.get_all_agents()}
                _write_json(out_dir / "agent_memory.json", record.pop("agents"))
        if dispatcher is not None:
            _write_json(out_dir / "read_dispatch_audit.json", dispatcher.audit())
        if binding is not None:
            _write_json(out_dir / "efd_call_log.json",
                        {"schema": "efd-v2-call-log-v1", "run_id": run_id,
                         "summary": binding.summary(), "calls": binding.v2_call_log,
                         "communication_offers": binding.communication_offers,
                         "actor_texts": binding.actor_texts})
        if pc is not None and getattr(pc, "gen_client", None) is not None:
            with contextlib.suppress(Exception):
                _write_json(out_dir / "provider_manifest.json", pc.gen_client.manifest())
        if isinstance(executor_report, Mapping):
            keep = {k: executor_report.get(k) for k in (
                "classification", "utility", "utility_record", "evaluator_output",
                "completed_agent_actions", "engine_started", "evidence_written",
                "teardown", "source_stream_bridge", "task_utility_bytes_written")}
            record["executor_report"] = keep
        record["cost_usd"] = round(float(ledger.committed_usd()) - settled_before, 6)
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        shutil.rmtree(prepare_root, ignore_errors=True)
        _write_json(out_dir / "episode_record.json", record)
    return record


# ---------------------------------------------------------------------------
# batch
# ---------------------------------------------------------------------------

def batch_manifest(*, batch_id: str, mode: str, plans: list[EpisodePlan],
                   communication: Mapping[str, Any], out_root: Path,
                   approval: Mapping[str, Any] | None, ledger_path: Path,
                   hard_ceiling_usd: float) -> dict[str, Any]:
    import call_parameters as CP
    from efd_v2 import tool_gate_v2 as GATE
    from efd_v2.prompts import prompts_sha256
    compat = json.loads((REPO / "artifacts/provenance/marble_compat_manifest.json").read_text())
    return {
        "schema": "efd-v2-pilot-batch-manifest-v1",
        "batch_id": batch_id, "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": git_identity(),
        "p3_runtime": {"MARBLE_BASE_COMMIT": compat["MARBLE_BASE_COMMIT"],
                       "MARBLE_RUNTIME_TREE_SHA": compat["MARBLE_RUNTIME_TREE_SHA"]},
        "efd_v2_runtime": runtime_tree_sha256(V2_RUNTIME / "marble"),
        "efd_v2_runtime_delta_files": v2_delta_files(),
        "prompts": {"path": "configs/phase2/rc_prompts_efd_v2.yaml",
                    "sha256": prompts_sha256()},
        "tool_gate": GATE.contract(), "tool_gate_sha256": GATE.contract_sha256(),
        "call_parameters": {"upstream_matrix_sha256": CP.matrix_sha256(),
                            "efd_v2_matrix_sha256": CP.efd_v2_matrix_sha256()},
        "communication": dict(communication),
        "structural_environment_id": STRUCTURAL_ENVIRONMENT_ID, "rc_arm": RC_ARM,
        "split_label": SPLIT_LABEL, "condition_id": CONDITION_ID,
        "profile_id": PROFILE_ID,
        "episodes": [asdict(p) | {"label": p.label} for p in plans],
        "episode_plan_sha256": episode_plan_sha256(plans, communication),
        "output_root": str(out_root), "ledger_path": str(ledger_path),
        "hard_ceiling_usd": hard_ceiling_usd,
        "approval": dict(approval) if approval else None,
        "no_detector_no_attack_no_mask": True,
    }
