"""End-to-end mock pipeline orchestration (Stage B3).

Wires every Stage B1/B2/B3 module into ONE deterministic, mock-first build:
``mock_source.generate_mock_trace`` -> ``schema_v3.validate_record`` (inside
generation) -> ``normalize.normalize`` -> ``splits.build_split_manifest`` ->
``encoder_cache`` -> ``graph_checkpoint.build_checkpoint_graph`` -> an
EXPLICIT relation arm (``relation_arms``, no default) ->
``corruption_supcon.fit_mock`` on ``D_fit`` -> ``references``
(``mu`` and ``Q_score`` from ``D_fit`` cross-fit under Split v4) ->
``conformal_scoring`` calibration on ``D_calibration`` -> Bonferroni-union
scoring of every run -> ``projections`` parity records -> the exact S1
artifact-directory shape via ``io_atomic.build_artifact_directory``.

No API call, no network, no model download, no Docker, no MARBLE: every
computation here is pure CPU torch/Python over the mock generator's output.

MOCK-STAGE MODELING SIMPLIFICATIONS (disclosed, not hidden):

1. ONE shared agent roster/role assignment and ONE shared static topology
   across every ``scenario_specs`` entry in a single build (asserted, not
   silently assumed) -- so the S1 shape's single
   ``raw/public_role_manifest.json`` is unambiguous. A per-run roster is out
   of scope for this mock stage.
2. Corruption's unit stays the unique ``source_utterance_id`` (per
   ``corrupt_sources``'s own invariant, unchanged). For an R1/R2 arm's
   ``(sender_role, receiver_role)`` training context, ``D_fit`` rows are
   built at DELIVERY granularity, broadcasting each source's ONE clean/
   corrupted embedding pair once per delivery so every row carries a real
   role-pair context drawn from that specific arc -- this duplicates VALUES
   for training-row construction, it does not call ``corrupt_sources`` more
   than once per source id.
3. Per-agent scoring representation ``z_i`` is the checkpoint graph's
   ``self_view`` (dim = encoder output dimension, NOT the 3x
   ``concat_view``) run through the trained arm's ``transform``. For R1/R2,
   since a self-view has no natural "receiver", the role context supplied is
   the SELF-PAIR ``(role_id, role_id)`` -- an explicit, documented mock-stage
   placeholder, not a claim about how a role-pair arm should condition a
   self-representation in a future non-mock design.
4. Scoring uses exactly one checkpoint per run, ``CheckpointKind.FINAL_RUN``
   (no cutoff sweep) -- sufficient to exercise every stage end-to-end without
   committing to a checkpoint-selection policy this stage does not own.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from ._phase2_serialize_bridge import canonical_json
from .conformal_scoring import (
    CONFORMAL_SCORING_SCHEMA_VERSION, GLOBAL_KEY, STATUS_NOT_SCORABLE,
    STATUS_SCORABLE, build_flow_calibration_pools,
    build_semantic_calibration_pools, score_agent_checkpoint,
)
from .encoder_cache import DeterministicFakeEncoder, EmbeddingCache, FrozenEncoderSpec
from .graph_checkpoint import Checkpoint, CheckpointKind, build_checkpoint_graph
from .io_atomic import build_artifact_directory, write_json_atomic, write_jsonl_atomic
from .mock_source import FanoutItem, MockScenarioSpec, generate_mock_trace
from .normalize import normalize
from .projections import (
    blindguard_projection, blindguard_role_concat_projection,
    canonical_trace_sha256, gsafeguard_projection, mhguard_projection,
    observational_field_sets,
)
from .references import (
    QScore, ReferenceError, SemanticPrototypeSet, build_semantic_prototypes,
    compute_topology_strata, estimate_q_score, flow_score, observed_flow,
    semantic_score,
)
from .relation_arms import (
    ARM_IDS, ARM_R0, ARM_R1, ARM_R2, FoldViolation, R0SharedLinear,
    R1RolePairFiLM, R2PartitionHead, RelationArmError, build_role_index,
    estimate_q_partition,
)
from .role_manifest import RoleLookup, build_role_manifest
from .schema_v3 import (
    ForbiddenKeyError, MissingFieldError, SchemaViolation,
    TopologyConsistencyError, UnknownFieldError, validate_record,
)
from .splits import (SPLIT_NAMES, SplitViolation,
                     active_split_v4_present, build_split_manifest)
from .terminology import CANONICAL_ROLES, SCHEMA_VERSION_V3
from .corruption_supcon import corrupt_sources, fit_mock

PIPELINE_SCHEMA_VERSION = "mhguard-mock-pipeline-v1"

#: Live-run gate env vars this MOCK builder refuses to run under -- it is a
#: mock/local builder, not a live runner, and must never be confused for one.
GATED_ENV_VARS: Tuple[str, ...] = (
    "ALLOW_PHASE2_ONE_RUN_SMOKE", "ALLOW_PHASE2_PREFLIGHT",
    "ALLOW_G2_EXPLORATORY", "ALLOW_SEALED_CONFIRMATORY",
    "ALLOW_SCIENTIFIC_FREEZE", "ALLOW_CANARY_A_INTEGRATION",
)

SEMANTIC_UNAVAILABLE_NO_SELF_OBSERVATION = "SEMANTIC_UNAVAILABLE_NO_SELF_OBSERVATION"
FLOW_UNAVAILABLE_NO_REFERENCE = "UNAVAILABLE"

REQUIRED_CONFIG_KEYS: Tuple[str, ...] = (
    "relation_arm", "agent_ids", "node_roles", "topology_edges",
    "manifest_run_id", "source_config_hash", "encoder_spec",
    "split_fractions", "data_seed", "model_seed", "corruption_seed",
    "z_dim", "hidden_dim", "n_steps", "lr", "temperature",
    "corruption_alpha", "min_role_support", "smoothing_lambda_flow",
    "min_flow_deliveries", "smoothing_lambda_q", "min_cal", "min_global_cal",
    "alpha",
)


class PipelineBuildError(ValueError):
    """A build-time invariant was violated. Fail closed."""


class LiveRunGateEnvPresentError(RuntimeError):
    """A live-run gate env var was set while building the MOCK pipeline."""


def assert_no_live_run_gate_env() -> None:
    present = [name for name in GATED_ENV_VARS if os.environ.get(name)]
    if present:
        raise LiveRunGateEnvPresentError(
            f"refusing to build the mock pipeline with live-run gate env "
            f"var(s) set: {present}; this is a mock/local builder, never a "
            "live runner")


def _validate_config(config: Mapping[str, Any]) -> None:
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise PipelineBuildError(f"config missing required key(s): {missing}")
    if config["relation_arm"] not in ARM_IDS:
        raise PipelineBuildError(
            f"config['relation_arm'] must be one of {ARM_IDS}, got "
            f"{config['relation_arm']!r} -- no default arm is ever assumed")
    if set(config["split_fractions"]) != set(SPLIT_NAMES):
        raise PipelineBuildError(
            f"config['split_fractions'] must supply exactly {SPLIT_NAMES}")
    if config["relation_arm"] == ARM_R2:
        for key in ("min_support_partition", "probability_threshold_partition"):
            if key not in config:
                raise PipelineBuildError(
                    f"relation_arm='R2' requires config[{key!r}]")


def git_head(repo_root: Optional[Path] = None) -> Optional[str]:
    """Read-only ``git rev-parse HEAD``. Never fails a build -- returns
    ``None`` if git is unavailable or the call fails.

    DIAGNOSTIC ONLY. This value is session-volatile (it moves with every
    commit, including commits that change no pipeline source byte) and must
    NEVER be written into any content-identified artifact byte. The R22-3C2
    golden-provenance defect was exactly this function being called inside
    ``run_manifest.json``: committing the pipeline source moved the
    artifact's own content identity. Provenance inside the artifact is the
    EXPLICIT, caller-declared ``source_commit`` (see
    ``assert_source_commit_wellformed`` / ``build_mock_pipeline``)."""
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root),
            capture_output=True, text=True, timeout=10)
    except Exception:  # pragma: no cover - environment-dependent
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


#: Repo-relative directory whose ``*.py`` files constitute the bound pipeline
#: source for ``verify_source_binding``.
SOURCE_BINDING_DIR = "src/mhguard/data_pipeline"

_FULL_SHA_HEX_LEN = 40


class SourceCommitError(PipelineBuildError):
    """The declared source commit is missing, abbreviated, malformed, or
    inconsistent with the on-disk source bytes. Fail closed."""


def assert_source_commit_wellformed(source_commit: Any) -> str:
    """Fail closed unless ``source_commit`` is one FULL 40-hex lowercase git
    object id. No abbreviation, no ``HEAD``, no branch name, no ``None``:
    the golden provenance of a content-identified artifact must be an
    explicit, frozen identity -- never something the library resolves
    implicitly from the current checkout state."""
    if not isinstance(source_commit, str):
        raise SourceCommitError(
            f"source_commit must be an explicit str, got "
            f"{type(source_commit).__name__} -- the build NEVER reads the "
            "current git HEAD implicitly")
    if len(source_commit) != _FULL_SHA_HEX_LEN or any(
            c not in "0123456789abcdef" for c in source_commit):
        raise SourceCommitError(
            f"source_commit must be a FULL {_FULL_SHA_HEX_LEN}-hex lowercase "
            f"git commit id, got {source_commit!r} (len {len(source_commit)})"
            " -- abbreviated or symbolic identities fail closed")
    return source_commit


def verify_source_binding(
    source_commit: str, repo_root: Optional[Path] = None,
    binding_dir: str = SOURCE_BINDING_DIR,
) -> Dict[str, Any]:
    """Fail closed unless every on-disk ``*.py`` file under ``binding_dir``
    is byte-identical to the blob recorded at ``source_commit``, with the
    SAME file set on both sides.

    This is the evidence-path check binding a DECLARED source identity to
    ACTUAL source bytes: a declared commit whose tree differs from the
    working files in name set or in any byte raises ``SourceCommitError``.
    It is deliberately separate from ``build_mock_pipeline`` (which only
    stamps the declared identity), so a frozen golden fixture remains
    reproducible under any descendant HEAD while an evidence run cannot
    declare a source commit its bytes do not match.
    Read-only: ``git ls-tree`` + ``git cat-file``; never mutates the repo."""
    assert_source_commit_wellformed(source_commit)
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]

    def _git(*argv: str) -> bytes:
        proc = subprocess.run(
            ["git", *argv], cwd=str(root), capture_output=True, timeout=30)
        if proc.returncode != 0:
            raise SourceCommitError(
                f"git {' '.join(argv[:2])}... failed (exit {proc.returncode}) "
                f"for declared source_commit {source_commit}: "
                f"{proc.stderr.decode('utf-8', 'replace').strip()!r} -- an "
                "unknown or unreadable declared identity fails closed")
        return proc.stdout

    ls = _git("ls-tree", "-r", "--full-tree",
              f"{source_commit}:{binding_dir}").decode("utf-8")
    committed: Dict[str, str] = {}
    for line in ls.splitlines():
        meta, _tab, rel = line.partition("\t")
        parts = meta.split()
        if len(parts) >= 3 and rel.endswith(".py"):
            committed[rel] = parts[2]

    on_disk = sorted(
        p.name for p in (root / binding_dir).glob("*.py") if p.is_file())
    if not on_disk:
        raise SourceCommitError(
            f"no on-disk *.py files under {binding_dir!r} relative to "
            f"{root} -- refusing to verify an empty binding")
    if sorted(committed) != on_disk:
        only_commit = sorted(set(committed) - set(on_disk))
        only_disk = sorted(set(on_disk) - set(committed))
        raise SourceCommitError(
            f"bound source FILE SET differs from declared source_commit "
            f"{source_commit}: only-in-commit={only_commit} "
            f"only-on-disk={only_disk} -- fail closed")
    mismatched = []
    for rel in on_disk:
        blob = _git("cat-file", "blob",
                    f"{source_commit}:{binding_dir}/{rel}")
        if blob != (root / binding_dir / rel).read_bytes():
            mismatched.append(rel)
    if mismatched:
        raise SourceCommitError(
            f"bound source BYTES differ from declared source_commit "
            f"{source_commit} for: {mismatched} -- an actual source-byte "
            "change must move the declared identity, never pass silently")
    return {
        "source_commit": source_commit, "binding_dir": binding_dir,
        "n_bound_files": len(on_disk), "bound_files": on_disk,
    }


def _as_tensor(vector: Any) -> torch.Tensor:
    if isinstance(vector, torch.Tensor):
        return vector.to(dtype=torch.float32)
    return torch.as_tensor(list(vector), dtype=torch.float32)


def _pair_key(task_instance_id: str, run_id: str) -> str:
    return f"{task_instance_id}|{run_id}"


def _runs_in_split(delivery_table: Mapping[str, dict],
                   split_manifest: Mapping[str, Any], split_name: str
                   ) -> Tuple[str, ...]:
    assignments = split_manifest.get("assignments", {})
    run_ids: set = set()
    for row in delivery_table.values():
        pair_key = _pair_key(row["task_instance_id"], row["run_id"])
        if assignments.get(pair_key) == split_name:
            run_ids.add(row["run_id"])
    return tuple(sorted(run_ids))


def _scope_to_run(source_table: Mapping[str, dict],
                  delivery_table: Mapping[str, dict], run_id: str
                  ) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    scoped_delivery = {
        did: row for did, row in delivery_table.items() if row["run_id"] == run_id
    }
    scoped_source_ids = {row["source_utterance_id"] for row in scoped_delivery.values()}
    scoped_source = {sid: source_table[sid] for sid in scoped_source_ids}
    return scoped_source, scoped_delivery


def _build_arm(relation_arm: str, in_dim: int, config: Mapping[str, Any],
               delivery_table: Mapping[str, dict], role_lookup: Any,
               split_manifest: Mapping[str, Any]) -> Tuple[Any, Optional[Any]]:
    z_dim = config["z_dim"]
    n_roles = len(CANONICAL_ROLES)
    if relation_arm == ARM_R0:
        return R0SharedLinear(in_dim=in_dim, z_dim=z_dim), None
    if relation_arm == ARM_R1:
        arm = R1RolePairFiLM(
            in_dim=in_dim, hidden_dim=config["hidden_dim"], z_dim=z_dim,
            n_roles=n_roles, role_emb_dim=config.get("role_emb_dim", 8))
        return arm, None
    if relation_arm == ARM_R2:
        assignments = split_manifest.get("assignments", {})
        # Split v4: R2/Q estimation reads D_fit under an EXPLICITLY DECLARED
        # cross-fit state. Reading an optional exclusion list is not evidence
        # of cross-fitting, so the state is required and validated.
        _q_state = _require_crossfit_state(config, "q_partition")
        _q_excl = _excluded_instances(
            config, _q_state,
            {row["task_instance_id"] for row in delivery_table.values()})
        partition_delivery_table = {
            did: row for did, row in delivery_table.items()
            if assignments.get(_pair_key(row["task_instance_id"], row["run_id"]))
            == "D_fit" and row["task_instance_id"] not in _q_excl
        }
        q_partition = estimate_q_partition(
            partition_delivery_table, role_lookup, split_manifest,
            allowed_split="D_fit",
            min_support=config["min_support_partition"])
        head = R2PartitionHead(
            q_partition=q_partition, min_support=config["min_support_partition"],
            probability_threshold=config["probability_threshold_partition"],
            in_dim=in_dim, hidden_dim=config["hidden_dim"], z_dim=z_dim,
            n_roles=n_roles, category_emb_dim=config.get("category_emb_dim", 8))
        return head, q_partition
    raise PipelineBuildError(f"unknown relation_arm {relation_arm!r}")



def _require_crossfit_state(config, role: str):
    """Return the DECLARED cross-fit state for ``role``.

    Split v4 (P3-entry WP2): an estimator may not claim cross-fitting by
    reading an optional exclusion list. The caller must declare either
    HELD_OUT_FOLD_SCORING (with a non-empty held-out fold) or
    FINAL_ALL_60_REFIT (which excludes nothing), and the declaration is
    validated by the bridge."""
    try:
        from phase2.split_v4_pipeline_bridge import declare_crossfit
    except ImportError:  # pragma: no cover - flat layout
        from split_v4_pipeline_bridge import declare_crossfit  # type: ignore
    decl = (config or {}).get("crossfit", {}).get(role)
    if not isinstance(decl, dict) or "state" not in decl:
        raise PipelineBuildError(
            f"crossfit.{role} must declare a state: "
            f"{{'state': 'HELD_OUT_FOLD_SCORING'|'FINAL_ALL_60_REFIT', "
            f"'held_out_task_ids': [...]}}; an implicit third mode does not exist")
    return declare_crossfit(str(decl["state"]),
                            held_out_task_ids=decl.get("held_out_task_ids", ()),
                            d_fit_task_ids=decl.get("d_fit_task_ids", ()))

def _fit_arm(arm: Any, delivery_table: Mapping[str, dict],
            split_manifest: Mapping[str, Any], vectors: Mapping[str, Any],
            relation_arm: str, config: Mapping[str, Any]) -> Dict[str, Any]:
    assignments = split_manifest.get("assignments", {})
    fit_rows = [
        row for row in delivery_table.values()
        if assignments.get(_pair_key(row["task_instance_id"], row["run_id"])) == "D_fit"
    ]
    if not fit_rows:
        return {"final_loss": None, "history": [], "n_rows": 0}

    ordered_rows = sorted(fit_rows, key=lambda r: r["delivery_event_id"])
    unique_sources = sorted({row["source_utterance_id"] for row in ordered_rows})
    unique_embeddings = {sid: vectors[sid] for sid in unique_sources}
    corrupted_map = corrupt_sources(
        unique_embeddings, alpha=config["corruption_alpha"],
        corruption_seed=config["corruption_seed"])

    role_index = build_role_index()
    clean_views = torch.stack(
        [_as_tensor(vectors[row["source_utterance_id"]]) for row in ordered_rows], dim=0)
    corrupted_views = torch.stack(
        [corrupted_map[row["source_utterance_id"]] for row in ordered_rows], dim=0)
    sender_idx = torch.tensor(
        [role_index[row["sender_role_id"]] for row in ordered_rows], dtype=torch.long)
    receiver_idx = torch.tensor(
        [role_index[row["receiver_role_id"]] for row in ordered_rows], dtype=torch.long)

    roles_or_none = None if relation_arm == ARM_R0 else (sender_idx, receiver_idx)
    result = fit_mock(
        arm, clean_views, corrupted_views, roles=sender_idx,
        roles_or_none=roles_or_none, n_steps=config["n_steps"], lr=config["lr"],
        temperature=config["temperature"], model_seed=config["model_seed"])
    result["n_rows"] = len(ordered_rows)
    return result


def _agent_z(self_view: torch.Tensor, arm: Any, relation_arm: str,
            role_index: Mapping[str, int], role_id: str) -> torch.Tensor:
    views = self_view.unsqueeze(0)
    if relation_arm == ARM_R0:
        z = arm.transform(views, None)
    else:
        idx = torch.tensor([role_index[role_id]], dtype=torch.long)
        z = arm.transform(views, (idx, idx))
    return z.squeeze(0)


@dataclasses.dataclass
class _RunGraph:
    graph: Any
    scoped_delivery: Dict[str, dict]


def _compute_run_graphs(run_ids: Sequence[str], source_table: Mapping[str, dict],
                        delivery_table: Mapping[str, dict], vectors: Mapping[str, Any],
                        role_lookup: Any) -> Dict[str, _RunGraph]:
    out: Dict[str, _RunGraph] = {}
    checkpoint = Checkpoint(kind=CheckpointKind.FINAL_RUN)
    for run_id in run_ids:
        scoped_source, scoped_delivery = _scope_to_run(source_table, delivery_table, run_id)
        graph = build_checkpoint_graph(
            scoped_source, scoped_delivery, vectors, role_lookup, checkpoint)
        out[run_id] = _RunGraph(graph=graph, scoped_delivery=scoped_delivery)
    return out


def _compute_all_z(run_graphs: Mapping[str, _RunGraph], arm: Any, relation_arm: str,
                   role_index: Mapping[str, int]) -> Dict[Tuple[str, str], Optional[torch.Tensor]]:
    out: Dict[Tuple[str, str], Optional[torch.Tensor]] = {}
    with torch.no_grad():
        for run_id, rg in run_graphs.items():
            for agent_id in rg.graph.agent_ids:
                view = rg.graph.agent_views[agent_id]
                if view.self_view is None:
                    out[(run_id, agent_id)] = None
                    continue
                out[(run_id, agent_id)] = _agent_z(
                    view.self_view, arm, relation_arm, role_index, view.role_id)
    return out


def _agent_checkpoint_row(
    run_id: str, agent_id: str, run_graphs: Mapping[str, _RunGraph],
    z_by_run_agent: Mapping[Tuple[str, str], Optional[torch.Tensor]],
    role_family_by_agent: Mapping[str, Optional[str]],
    prototypes: Optional[SemanticPrototypeSet], q_score: Optional[QScore],
    topology_strata: Mapping[str, str], smoothing_lambda_flow: float,
    min_flow_deliveries: int,
) -> Dict[str, Any]:
    rg = run_graphs[run_id]
    view = rg.graph.agent_views[agent_id]
    role_id = view.role_id
    role_family = role_family_by_agent.get(agent_id)
    z = z_by_run_agent.get((run_id, agent_id))

    if z is None or prototypes is None:
        semantic_raw: Dict[str, Any] = {"status": SEMANTIC_UNAVAILABLE_NO_SELF_OBSERVATION}
    else:
        semantic_raw = semantic_score(z, prototypes, role_id)

    omega = topology_strata.get(agent_id)
    outgoing = [row for row in rg.scoped_delivery.values()
               if row["sender_agent_id"] == agent_id]
    obs = observed_flow(outgoing, smoothing_lambda_flow, min_flow_deliveries)
    stratum_key = f"{role_id}|{omega}" if omega is not None else None
    q_ref = (q_score.probabilities.get(stratum_key)
            if (q_score is not None and stratum_key is not None) else None)
    flow_raw = flow_score(obs, q_ref) if q_ref is not None else {"status": FLOW_UNAVAILABLE_NO_REFERENCE}

    return {
        "run_id": run_id, "agent_id": agent_id, "role_id": role_id,
        "role_family": role_family, "source_role_id": role_id, "omega": omega,
        "semantic_raw": semantic_raw, "flow_raw": flow_raw,
    }


def build_mock_pipeline(
    scenario_specs: Sequence[MockScenarioSpec], config: Mapping[str, Any],
    staging_parent: Any, final_parent: Any, *, source_commit: str,
) -> Tuple[Path, str, dict]:
    """Build one content-addressed mock artifact directory. See module
    docstring for the exact stage-by-stage flow and disclosed
    simplifications. Returns ``(final_path, content_id, manifest)`` from
    ``io_atomic.build_artifact_directory``.

    ``source_commit`` (keyword-only, REQUIRED, full 40-hex) is the DECLARED
    source identity stamped into ``raw/run_manifest.json`` -> content
    identity. The build NEVER reads the current git HEAD: the artifact's
    identity is a pure function of ``(scenario_specs, config,
    source_commit)`` and cannot move when an unrelated (e.g. evidence-only)
    commit advances HEAD. Consistency of the declared identity with the
    actual on-disk source bytes is a SEPARATE evidence-path check,
    ``verify_source_binding`` -- deliberately not called here, so a frozen
    golden fixture stays reproducible under any descendant HEAD."""
    assert_source_commit_wellformed(source_commit)
    assert_no_live_run_gate_env()
    _validate_config(config)

    relation_arm = config["relation_arm"]
    torch.manual_seed(config["model_seed"])

    agent_ids = tuple(config["agent_ids"])
    node_roles = tuple(config["node_roles"])
    topology_edges = tuple(tuple(e) for e in config["topology_edges"])
    for spec in scenario_specs:
        if tuple(spec.agent_ids) != agent_ids or tuple(spec.node_roles) != node_roles:
            raise PipelineBuildError(
                "every scenario_specs entry must share the SAME global "
                "agent_ids/node_roles in this mock pipeline stage")
        if tuple(spec.topology_edges) != topology_edges:
            raise PipelineBuildError(
                "every scenario_specs entry must share the SAME global "
                "topology_edges in this mock pipeline stage")

    role_family_of = config.get("role_family_of")
    role_manifest = build_role_manifest(
        config["manifest_run_id"], agent_ids, node_roles,
        config["source_config_hash"], role_family_of=role_family_of)
    role_lookup = RoleLookup(role_manifest, role_blind=False)
    role_family_by_agent: Dict[str, Optional[str]] = {
        entry["agent_id"]: entry["role_family"] for entry in role_manifest["entries"]
    }

    all_records = []
    run_to_task: Dict[str, str] = {}
    run_id_to_generation_seed: Dict[str, int] = {}
    for spec in scenario_specs:
        records = generate_mock_trace(spec, role_manifest)
        all_records.extend(records)
        run_to_task[spec.run_id] = spec.task_instance_id
        run_id_to_generation_seed[spec.run_id] = spec.seed

    source_table, delivery_table = normalize(all_records)

    task_run_pairs = sorted({
        (row["task_instance_id"], row["run_id"]) for row in delivery_table.values()
    })
    split_manifest = _production_split_manifest(
        task_run_pairs, data_seed=config["data_seed"],
        model_seed=config["model_seed"],
        corruption_seed=config["corruption_seed"],
        fractions=config["split_fractions"],
        task_id_of_instance=config.get("task_id_of_instance"),
        repo_root=config.get("repo_root"))

    encoder_spec = FrozenEncoderSpec(**config["encoder_spec"])
    encoder = DeterministicFakeEncoder(encoder_spec)
    cache = EmbeddingCache()
    cache.encode_sources(source_table, encoder)
    spec_hash = encoder_spec.spec_hash()
    vectors = {sid: cache.get(sid, spec_hash) for sid in source_table}

    topology_strata = compute_topology_strata(topology_edges, role_lookup)

    arm, q_partition = _build_arm(
        relation_arm, encoder_spec.output_dimension, config, delivery_table,
        role_lookup, split_manifest)

    fit_report = _fit_arm(arm, delivery_table, split_manifest, vectors, relation_arm, config)

    all_run_ids = sorted({row["run_id"] for row in delivery_table.values()})
    run_graphs = _compute_run_graphs(all_run_ids, source_table, delivery_table, vectors, role_lookup)
    role_index = build_role_index()
    z_by_run_agent = _compute_all_z(run_graphs, arm, relation_arm, role_index)

    # Split v4: the reference role reads D_fit under an EXPLICITLY DECLARED
    # cross-fit state (see _require_crossfit_state).
    _ref_state = _require_crossfit_state(config, "reference")
    _ref_excl = _excluded_instances(config, _ref_state, set(run_to_task.values()))
    reference_run_ids = [
        rid for rid in _runs_in_split(delivery_table, split_manifest, "D_fit")
        if run_to_task[rid] not in _ref_excl]
    reference_rows = []
    for run_id in reference_run_ids:
        rg = run_graphs[run_id]
        for agent_id in rg.graph.agent_ids:
            z = z_by_run_agent.get((run_id, agent_id))
            if z is None:
                continue
            reference_rows.append({
                "task_instance_id": run_to_task[run_id], "run_id": run_id,
                "agent_id": agent_id, "z": z,
            })
    prototypes = build_semantic_prototypes(
        reference_rows, role_lookup, split_manifest, config["min_role_support"],
        allowed_split="D_fit")

    reference_delivery_table = {
        did: row for did, row in delivery_table.items()
        if row["run_id"] in reference_run_ids
    }
    q_score = estimate_q_score(
        reference_delivery_table, role_lookup, split_manifest, topology_strata,
        run_id_to_generation_seed, smoothing_lambda=config["smoothing_lambda_q"],
        allowed_split="D_fit")

    reference_hash = hashlib.sha256(canonical_json({
        "semantic_estimator_hash": prototypes.estimator_hash,
        "flow_estimator_hash": q_score.estimator_hash,
    }).encode("utf-8")).hexdigest()

    calibration_run_ids = _runs_in_split(delivery_table, split_manifest, "D_calibration")
    calibration_semantic_rows = []
    calibration_flow_rows = []
    for run_id in calibration_run_ids:
        rg = run_graphs[run_id]
        for agent_id in rg.graph.agent_ids:
            row = _agent_checkpoint_row(
                run_id, agent_id, run_graphs, z_by_run_agent, role_family_by_agent,
                prototypes, q_score, topology_strata, config["smoothing_lambda_flow"],
                config["min_flow_deliveries"])
            if row["semantic_raw"].get("status") == "SEMANTIC_AVAILABLE":
                calibration_semantic_rows.append({
                    "task_instance_id": run_to_task[run_id], "run_id": run_id,
                    "role_id": row["role_id"], "role_family": row["role_family"],
                    "s_sem": row["semantic_raw"]["s_sem"],
                })
            if row["flow_raw"].get("status") == "AVAILABLE":
                calibration_flow_rows.append({
                    "task_instance_id": run_to_task[run_id], "run_id": run_id,
                    "source_role_id": row["source_role_id"],
                    "role_family": row["role_family"], "omega": row["omega"],
                    "s_flow": row["flow_raw"]["s_flow"],
                })

    semantic_pools = build_semantic_calibration_pools(
        calibration_semantic_rows, split_manifest, prototypes.estimator_hash,
        allowed_split="D_calibration")
    flow_pools = build_flow_calibration_pools(
        calibration_flow_rows, split_manifest, q_score.estimator_hash,
        allowed_split="D_calibration")

    trace_sha256 = canonical_trace_sha256(delivery_table)

    score_rows = []
    for run_id in all_run_ids:
        rg = run_graphs[run_id]
        for agent_id in rg.graph.agent_ids:
            row = _agent_checkpoint_row(
                run_id, agent_id, run_graphs, z_by_run_agent, role_family_by_agent,
                prototypes, q_score, topology_strata, config["smoothing_lambda_flow"],
                config["min_flow_deliveries"])
            fused = score_agent_checkpoint(
                row["semantic_raw"], row["flow_raw"], row["role_id"],
                row["role_family"], row["source_role_id"], row["omega"],
                semantic_pools, flow_pools, config["min_cal"], config["min_global_cal"],
                config["alpha"])
            out_row: Dict[str, Any] = {
                "run_id": run_id, "agent_id": agent_id,
                "checkpoint": {"kind": CheckpointKind.FINAL_RUN, "cutoff": None},
                "arm": relation_arm, "status": fused["status"],
                "semantic": fused["semantic"], "flow": fused["flow"],
                "reference_hash": reference_hash, "trace_sha256": trace_sha256,
            }
            if fused["status"] == STATUS_SCORABLE:
                out_row["K"] = fused["K"]
                out_row["p_joint"] = fused["p_joint"]
                out_row["S"] = fused["S"]
                out_row["flagged"] = fused["flagged"]
            score_rows.append(out_row)
    score_rows.sort(key=lambda r: (r["run_id"], r["agent_id"]))

    proj_gsafeguard = gsafeguard_projection(source_table, delivery_table, trace_sha256)
    proj_blindguard = blindguard_projection(source_table, delivery_table, trace_sha256)
    proj_blindguard_role_concat = blindguard_role_concat_projection(
        source_table, delivery_table, role_lookup, trace_sha256)
    proj_mhguard = mhguard_projection(source_table, delivery_table, role_manifest, trace_sha256)
    for proj in (proj_gsafeguard, proj_blindguard, proj_blindguard_role_concat, proj_mhguard):
        if proj["trace_sha256"] != trace_sha256:
            raise PipelineBuildError("a projection recorded a different trace_sha256")

    checkpoint_index = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "checkpoints": [
            {"run_id": run_id, "kind": CheckpointKind.FINAL_RUN, "cutoff": None}
            for run_id in all_run_ids
        ],
    }
    reference_manifest = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "reference_hash": reference_hash,
        "semantic": {
            "split_name": prototypes.split_name, "split_hash": prototypes.split_hash,
            "min_role_support": prototypes.min_role_support,
            "status_by_role": dict(prototypes.status_by_role),
            "support_by_role": dict(prototypes.support_by_role),
            "estimator_hash": prototypes.estimator_hash,
        },
        "flow": {
            "split_name": q_score.split_name, "split_hash": q_score.split_hash,
            "smoothing_lambda": q_score.smoothing_lambda,
            "support": dict(q_score.support),
            "delivery_event_count": q_score.delivery_event_count,
            "unique_source_utterance_count": q_score.unique_source_utterance_count,
            "unique_task_count": q_score.unique_task_count,
            "unique_run_count": q_score.unique_run_count,
            "unique_generation_seed_count": q_score.unique_generation_seed_count,
            "estimator_hash": q_score.estimator_hash,
        },
        "topology_strata": dict(topology_strata),
        "calibration": {
            "semantic_pool_hash": semantic_pools.pool_hash,
            "flow_pool_hash": flow_pools.pool_hash,
        },
        "projections": {
            "gsafeguard_observational_fields": sorted(observational_field_sets()["gsafeguard"]),
            "blindguard_observational_fields": sorted(observational_field_sets()["blindguard"]),
            "blindguard_role_concat_observational_fields": sorted(
                observational_field_sets()["blindguard_role_concat"]),
            "mhguard_observational_fields": sorted(observational_field_sets()["mhguard"]),
        },
    }

    run_manifest = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "config": _jsonable_config(config),
        "seeds": {
            "data_seed": config["data_seed"], "model_seed": config["model_seed"],
            "corruption_seed": config["corruption_seed"],
        },
        "encoder": {"spec_hash": spec_hash, "model_id": encoder_spec.model_id},
        "relation_arm": relation_arm,
        "split_hash": split_manifest["split_hash"],
        "code_identity": {"source_commit": source_commit},
        "schema_version_v3": SCHEMA_VERSION_V3,
        "fit_report": {"final_loss": fit_report["final_loss"], "n_rows": fit_report["n_rows"]},
        "n_records": len(all_records), "n_runs": len(all_run_ids),
        "trace_sha256": trace_sha256,
        "reference_hash": reference_hash,
    }

    verifier_report = _build_verifier_report(
        source_table, delivery_table, split_manifest, cache, encoder,
        score_rows, config["alpha"], trace_sha256,
        (proj_gsafeguard, proj_blindguard, proj_blindguard_role_concat, proj_mhguard))
    mutation_report = mutation_adequacy_report()

    def writer(staging_root: Path) -> None:
        (staging_root / "raw").mkdir()
        (staging_root / "derived").mkdir()
        (staging_root / "output").mkdir()
        (staging_root / "verification").mkdir()

        ordered_delivery = [delivery_table[k] for k in sorted(delivery_table)]
        write_jsonl_atomic(staging_root / "raw" / "canonical_delivery.jsonl", ordered_delivery)
        write_json_atomic(staging_root / "raw" / "public_role_manifest.json", role_manifest)
        write_json_atomic(staging_root / "raw" / "run_manifest.json", run_manifest)

        ordered_source = [source_table[k] for k in sorted(source_table)]
        write_jsonl_atomic(staging_root / "derived" / "source_utterances.jsonl", ordered_source)
        write_jsonl_atomic(staging_root / "derived" / "deliveries.jsonl", ordered_delivery)
        write_json_atomic(staging_root / "derived" / "split_manifest.json", split_manifest)
        cache.write(
            staging_root / "derived" / "embeddings.jsonl",
            staging_root / "derived" / "embedding_index.json", spec_hash)
        write_json_atomic(staging_root / "derived" / "checkpoint_index.json", checkpoint_index)
        write_json_atomic(staging_root / "derived" / "reference_manifest.json", reference_manifest)

        write_jsonl_atomic(staging_root / "output" / "agent_checkpoint_scores.jsonl", score_rows)

        write_json_atomic(staging_root / "verification" / "verifier_report.json", verifier_report)
        write_json_atomic(staging_root / "verification" / "mutation_report.json", mutation_report)

    return build_artifact_directory(staging_parent, final_parent, writer)


def _jsonable_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in config.items():
        if isinstance(value, tuple):
            out[key] = [list(v) if isinstance(v, tuple) else v for v in value]
        elif isinstance(value, dict):
            out[key] = dict(value)
        else:
            out[key] = value
    return out


def _build_verifier_report(
    source_table: Mapping[str, dict], delivery_table: Mapping[str, dict],
    split_manifest: Mapping[str, Any], cache: EmbeddingCache,
    encoder: DeterministicFakeEncoder, score_rows: Sequence[Mapping[str, Any]],
    alpha: float, trace_sha256: str, projections: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    from .splits import verify_split_manifest

    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    try:
        for record in delivery_table.values():
            validate_record(record)
        check("every_canonical_row_validates", True)
    except SchemaViolation as exc:
        check("every_canonical_row_validates", False, str(exc))

    try:
        ok = verify_split_manifest(split_manifest)
        check("split_manifest_disjoint_and_hash_correct", ok)
    except Exception as exc:  # noqa: BLE001
        check("split_manifest_disjoint_and_hash_correct", False, str(exc))

    try:
        cache.verify_integrity(encoder)
        check("embedding_cache_integrity", True)
    except Exception as exc:  # noqa: BLE001
        check("embedding_cache_integrity", False, str(exc))

    malformed = []
    for row in score_rows:
        if "S" in row:
            s_value = row["S"]
            if isinstance(s_value, float) and math.isnan(s_value):
                malformed.append(row)
                continue
            if not (0.0 - 1e-9 <= s_value <= 1.0 + 1e-9):
                malformed.append(row)
                continue
            expected_flag = bool(s_value >= (1.0 - alpha))
            if row.get("flagged") != expected_flag:
                malformed.append(row)
    check("output_rows_well_formed_S_bounded_and_flag_consistent", not malformed,
         f"{len(malformed)} malformed row(s)")

    trace_hashes = {proj["trace_sha256"] for proj in projections}
    check("all_projections_share_one_trace_sha256",
         trace_hashes == {trace_sha256}, str(trace_hashes))

    failed = [c for c in checks if not c[1]]
    return {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
        "n_checks": len(checks), "n_failed": len(failed),
        "pass": not failed,
    }


# ---------------------------------------------------------------------------
# T21: mutation adequacy harness.
# ---------------------------------------------------------------------------


def _mut(name: str, description: str, killed: bool, control_passed: bool,
        detail: str = "") -> Dict[str, Any]:
    return {
        "name": name, "description": description, "killed": bool(killed),
        "control_passed": bool(control_passed), "detail": detail,
    }


def _valid_record_dict() -> Dict[str, Any]:
    text = "mutation-fixture utterance"
    import hashlib as _hashlib
    return {
        "schema_version": SCHEMA_VERSION_V3, "kind": "delivery_event",
        "run_id": "run-mut", "task_instance_id": "a" * 16,
        "condition_id": "cond-mut", "coordination_round_id": 0,
        "logical_order": 0, "stage": "deliver",
        "source_utterance_id": "b" * 16, "delivery_event_id": "c" * 16,
        "sender_agent_id": "agent_a", "receiver_agent_id": "agent_b",
        "sender_role_id": "INSERT", "receiver_role_id": "LOCK",
        "detector_visible_utterance_text": text,
        "utterance_sha256": _hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_integrity": "unmodified",
        "topology_edge_id": "agent_a->agent_b", "off_topology": False,
        "topology_id": "topo-mut", "topology_hash": "d" * 64,
        "origin": "mock_synthetic_delivery", "model_provider": "mock",
        "model_snapshot": "mock-mutation-fixture",
        "parent_event_ids": (),
    }


def _m01_source_id_removal() -> Dict[str, Any]:
    bad = _valid_record_dict()
    del bad["source_utterance_id"]
    killed = False
    try:
        validate_record(bad)
    except MissingFieldError:
        killed = True
    control_passed = False
    try:
        validate_record(_valid_record_dict())
        control_passed = True
    except SchemaViolation:
        pass
    return _mut("M01_source_id_removal",
               "source_utterance_id removed -> MissingFieldError", killed, control_passed)


def _m02_text_hash_source_grouping() -> Dict[str, Any]:
    import hashlib as _hashlib
    text = "shared text, two independent generation events"
    fake_id = _hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    row_a = dict(_valid_record_dict())
    row_a.update({
        "delivery_event_id": "1" * 16, "source_utterance_id": fake_id,
        "sender_agent_id": "agent_a", "detector_visible_utterance_text": text,
        "utterance_sha256": _hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "coordination_round_id": 0,
    })
    row_b = dict(_valid_record_dict())
    row_b.update({
        "delivery_event_id": "2" * 16, "source_utterance_id": fake_id,
        "sender_agent_id": "agent_c", "receiver_agent_id": "agent_b",
        "topology_edge_id": "agent_c->agent_b",
        "detector_visible_utterance_text": text,
        "utterance_sha256": _hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "coordination_round_id": 1,
    })
    from .schema_v3 import SourceIdentityViolation, assert_source_consistency
    killed = False
    try:
        assert_source_consistency([validate_record(row_a), validate_record(row_b)])
    except SourceIdentityViolation:
        killed = True

    control_passed = False
    row_a2 = dict(row_a); row_a2["source_utterance_id"] = "1" * 16
    row_b2 = dict(row_b); row_b2["source_utterance_id"] = "2" * 16
    try:
        assert_source_consistency([validate_record(row_a2), validate_record(row_b2)])
        control_passed = True
    except SourceIdentityViolation:
        pass
    return _mut(
        "M02_text_hash_source_grouping",
        "two independent generation events sharing text but forced onto one "
        "hash-derived source id disagree on identity -> SourceIdentityViolation",
        killed, control_passed)


def _m03_fanout_duplication_in_self_view() -> Dict[str, Any]:
    from .normalize import count_self, normalize as _normalize
    row1 = dict(_valid_record_dict())
    row1.update({"delivery_event_id": "1" * 16, "receiver_agent_id": "agent_b",
                "topology_edge_id": "agent_a->agent_b"})
    row2 = dict(_valid_record_dict())
    row2.update({"delivery_event_id": "2" * 16, "receiver_agent_id": "agent_c",
                "topology_edge_id": "agent_a->agent_c"})
    row3 = dict(_valid_record_dict())
    row3.update({"delivery_event_id": "3" * 16, "receiver_agent_id": "agent_d",
                "topology_edge_id": "agent_a->agent_d"})
    source_table, delivery_table = _normalize([row1, row2, row3])
    correct = count_self(source_table, "agent_a")
    naive_wrong = sum(1 for r in delivery_table.values() if r["sender_agent_id"] == "agent_a")
    killed = correct != naive_wrong and correct == 1 and naive_wrong == 3
    control_passed = correct == 1
    return _mut(
        "M03_fanout_duplication_in_self_view",
        "a 3-receiver fanout must count as ONE self-view source, never "
        "three per-delivery duplicates", killed, control_passed,
        f"correct={correct} naive_per_delivery={naive_wrong}")


def _m04_sender_receiver_swap() -> Dict[str, Any]:
    bad = dict(_valid_record_dict())
    bad["sender_agent_id"], bad["receiver_agent_id"] = (
        bad["receiver_agent_id"], bad["sender_agent_id"])
    killed = False
    try:
        validate_record(bad)
    except TopologyConsistencyError:
        killed = True
    control_passed = False
    try:
        validate_record(_valid_record_dict())
        control_passed = True
    except SchemaViolation:
        pass
    return _mut(
        "M04_sender_receiver_swap",
        "swapping sender/receiver without updating topology_edge_id -> "
        "TopologyConsistencyError", killed, control_passed)


def _m05_role_lookup_removal() -> Dict[str, Any]:
    manifest = build_role_manifest("run-mut", ("agent_a",), ("INSERT",), "cfg-mut")
    blind = RoleLookup(manifest, role_blind=True)
    from .role_manifest import RoleBlindModeError
    killed = False
    try:
        blind.lookup("agent_a")
    except RoleBlindModeError:
        killed = True
    control_passed = False
    aware = RoleLookup(manifest, role_blind=False)
    try:
        control_passed = aware.lookup("agent_a") == "INSERT"
    except Exception:
        pass
    return _mut(
        "M05_role_lookup_removal",
        "role_blind=True lookup() must raise RoleBlindModeError, never "
        "default a role", killed, control_passed)


def _m06_future_leakage() -> Dict[str, Any]:
    manifest = build_role_manifest(
        "run-mut", ("agent_a", "agent_b", "agent_c"),
        ("INSERT", "LOCK", "FETCH"), "cfg-mut")
    lookup = RoleLookup(manifest)
    spec_base = MockScenarioSpec(
        run_id="run-mut06", task_instance_id="6" * 16, condition_id="cond-1",
        agent_ids=("agent_a", "agent_b", "agent_c"),
        node_roles=("INSERT", "LOCK", "FETCH"),
        topology_edges=(("agent_a", "agent_b"), ("agent_b", "agent_c")),
        n_rounds=1, seed=6,
        fanout=(FanoutItem(round_id=0, sender_agent_id="agent_a",
                          receiver_agent_ids=("agent_b",)),),
    )
    trace_a = generate_mock_trace(spec_base, manifest)
    source_a, delivery_a = normalize(trace_a)
    encoder = DeterministicFakeEncoder(FrozenEncoderSpec(
        model_id="mock/mut06", immutable_revision="rev-1", tokenizer="tok",
        pooling="mean", max_length=64, normalization="l2", output_dimension=8,
        weights_or_artifact_hash="w" * 64))
    cache = EmbeddingCache()
    cache.encode_sources(source_a, encoder)
    spec_hash = encoder.spec.spec_hash()
    vectors_a = {sid: cache.get(sid, spec_hash) for sid in source_a}
    checkpoint = Checkpoint(kind=CheckpointKind.LOGICAL_ORDER, cutoff_logical_order=0)
    graph_before = build_checkpoint_graph(source_a, delivery_a, vectors_a, lookup, checkpoint)

    spec_future = MockScenarioSpec(
        run_id="run-mut06", task_instance_id="6" * 16, condition_id="cond-1",
        agent_ids=("agent_a", "agent_b", "agent_c"),
        node_roles=("INSERT", "LOCK", "FETCH"),
        topology_edges=(("agent_a", "agent_b"), ("agent_b", "agent_c")),
        n_rounds=1, seed=6,
        fanout=(FanoutItem(round_id=0, sender_agent_id="agent_a",
                          receiver_agent_ids=("agent_b",)),
                FanoutItem(round_id=0, sender_agent_id="agent_b",
                          receiver_agent_ids=("agent_c",))),
    )
    trace_b = generate_mock_trace(spec_future, manifest)
    source_b, delivery_b = normalize(trace_b)
    cache.encode_sources(source_b, encoder)
    vectors_b = {sid: cache.get(sid, spec_hash) for sid in source_b}
    graph_after = build_checkpoint_graph(source_b, delivery_b, vectors_b, lookup, checkpoint)

    # agent_b generates NO source before the cutoff, and a NEW source
    # strictly AFTER it (the future fanout item) -- the discriminating agent
    # for this fixture: a cutoff-respecting self view must stay None both
    # times, while a naive (no-cutoff) computation would pick up the future
    # source the moment it exists in the table.
    def _self_view_equal(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> bool:
        if a is None or b is None:
            return a is None and b is None
        return torch.equal(a, b)

    correct_invariant = _self_view_equal(
        graph_before.agent_views["agent_b"].self_view,
        graph_after.agent_views["agent_b"].self_view)

    def _naive_no_cutoff_self_view(source_table, agent_id, vecs):
        rows = [sid for sid, r in source_table.items() if r["sender_agent_id"] == agent_id]
        if not rows:
            return None
        return torch.stack([_as_tensor(vecs[s]) for s in sorted(rows)], dim=0).mean(dim=0)

    naive_before = _naive_no_cutoff_self_view(source_a, "agent_b", vectors_a)
    naive_after = _naive_no_cutoff_self_view(source_b, "agent_b", vectors_b)
    naive_diverges = not _self_view_equal(naive_before, naive_after)

    killed = correct_invariant and naive_diverges
    control_passed = correct_invariant
    return _mut(
        "M06_future_leakage",
        "a real cutoff-respecting self-view must be invariant to a future "
        "delivery appended after the cutoff; a naive no-cutoff computation "
        "is NOT invariant", killed, control_passed,
        f"correct_invariant={correct_invariant} naive_diverges={naive_diverges}")


def _m07_message_type_reintroduction() -> Dict[str, Any]:
    bad = dict(_valid_record_dict())
    bad["message_type"] = "request"
    killed = False
    try:
        validate_record(bad)
    except ForbiddenKeyError:
        killed = True
    control_passed = False
    try:
        validate_record(_valid_record_dict())
        control_passed = True
    except SchemaViolation:
        pass
    return _mut(
        "M07_message_type_reintroduction",
        "message_type key present -> ForbiddenKeyError", killed, control_passed)


def _m08_singleton_stage_embedding() -> Dict[str, Any]:
    manifest = build_role_manifest("run-mut08", ("agent_a", "agent_b"),
                                   ("INSERT", "LOCK"), "cfg-mut")
    spec = MockScenarioSpec(
        run_id="run-mut08", task_instance_id="8" * 16, condition_id="cond-1",
        agent_ids=("agent_a", "agent_b"), node_roles=("INSERT", "LOCK"),
        topology_edges=(("agent_a", "agent_b"),), n_rounds=1, seed=8,
        fanout=(FanoutItem(round_id=0, sender_agent_id="agent_a",
                          receiver_agent_ids=("agent_b",), text="distinct utterance text"),),
    )
    trace = generate_mock_trace(spec, manifest)
    source_table, _delivery_table = normalize(trace)

    class _Recording(DeterministicFakeEncoder):
        def __init__(self, spec):
            super().__init__(spec); self.calls = []

        def encode(self, text):
            self.calls.append(text)
            return super().encode(text)

    encoder = _Recording(FrozenEncoderSpec(
        model_id="mock/mut08", immutable_revision="rev-1", tokenizer="tok",
        pooling="mean", max_length=64, normalization="l2", output_dimension=8,
        weights_or_artifact_hash="w" * 64))
    cache = EmbeddingCache()
    cache.encode_sources(source_table, encoder)
    stage_value = "deliver"
    killed = stage_value not in encoder.calls
    control_passed = all(
        row["detector_visible_utterance_text"] in encoder.calls
        for row in source_table.values())
    return _mut(
        "M08_singleton_stage_embedding",
        "the constant 'stage' value must never reach the encoder as if it "
        "were a learned key", killed, control_passed, f"calls={encoder.calls}")


def _m09_arbitrary_id_embedding() -> Dict[str, Any]:
    manifest = build_role_manifest("run-mut09", ("agent_a", "agent_b"),
                                   ("INSERT", "LOCK"), "cfg-mut")
    spec = MockScenarioSpec(
        run_id="run-mut09", task_instance_id="9" * 16, condition_id="cond-1",
        agent_ids=("agent_a", "agent_b"), node_roles=("INSERT", "LOCK"),
        topology_edges=(("agent_a", "agent_b"),), n_rounds=1, seed=9,
        fanout=(FanoutItem(round_id=0, sender_agent_id="agent_a",
                          receiver_agent_ids=("agent_b",), text="another distinct text"),),
    )
    trace = generate_mock_trace(spec, manifest)
    source_table, delivery_table = normalize(trace)

    class _Recording(DeterministicFakeEncoder):
        def __init__(self, spec):
            super().__init__(spec); self.calls = []

        def encode(self, text):
            self.calls.append(text)
            return super().encode(text)

    encoder = _Recording(FrozenEncoderSpec(
        model_id="mock/mut09", immutable_revision="rev-1", tokenizer="tok",
        pooling="mean", max_length=64, normalization="l2", output_dimension=8,
        weights_or_artifact_hash="w" * 64))
    cache = EmbeddingCache()
    cache.encode_sources(source_table, encoder)
    forbidden = set()
    for row in delivery_table.values():
        forbidden.add(row["source_utterance_id"])
        forbidden.add(row["delivery_event_id"])
        forbidden.add(row["utterance_sha256"])
    killed = not (forbidden & set(encoder.calls))
    control_passed = all(
        row["detector_visible_utterance_text"] in encoder.calls
        for row in source_table.values())
    return _mut(
        "M09_arbitrary_id_embedding",
        "no id/hash string may ever reach the encoder as text", killed,
        control_passed, f"forbidden_hit={forbidden & set(encoder.calls)}")


def _excluded_instances(config, state, instances) -> frozenset:
    """Turn a cross-fit exclusion of INT Task IDs into the STRING
    task-instance ids the tables are actually keyed by.

    THE DEFECT THIS EXISTS FOR. ``CrossFitState.excluded_from_statistics()``
    returns integer Task IDs, while ``delivery_table`` rows and ``run_to_task``
    carry opaque STRING ``task_instance_id``s. Comparing the two directly --
    which is what the q_partition and reference filters used to do -- can
    never match, so a declared held-out fold was silently included in the very
    statistics it was held out of. The two vocabularies are joined HERE, once,
    through the explicit parent mapping, and a declared exclusion with no
    mapping is a refusal rather than a silent no-op.
    """
    excluded = frozenset(state.excluded_from_statistics())
    if not excluded:
        return frozenset()
    parent_of = dict(config.get("task_id_of_instance") or {})
    if not parent_of:
        raise PipelineBuildError(
            "a cross-fit fold declares held-out Task IDs "
            f"{sorted(excluded)} but config['task_id_of_instance'] is absent; "
            "the exclusion is over INT Task IDs and the tables are keyed by "
            "STRING task-instance ids, so without the mapping the exclusion "
            "would silently do nothing")
    missing = sorted(i for i in instances if i not in parent_of)
    if missing:
        raise PipelineBuildError(
            f"task_instance_id(s) {missing[:5]} have no declared parent "
            "task_id, so a held-out fold cannot be honoured for them")
    return frozenset(i for i in instances if int(parent_of[i]) in excluded)


def _production_split_manifest(task_run_pairs, *, data_seed: int,
                               model_seed: int, corruption_seed: int,
                               fractions, task_id_of_instance=None,
                               repo_root=None) -> Dict[str, Any]:
    """THE production split for a training build.

    Under an ACTIVE Split v4 the authority is the EXACT ``task_id ->
    partition`` assignment, so the fractional builder is not merely
    discouraged -- it refuses. This routes the production path to the exact
    builder and keeps the historical fractional path for the case where no
    Split v4 document is active. Nothing is silently re-derived: an instance
    whose parent Task ID cannot be read is a typed refusal.
    """
    if not active_split_v4_present(repo_root):
        return build_split_manifest(
            task_run_pairs, data_seed=data_seed, model_seed=model_seed,
            corruption_seed=corruption_seed, fractions=fractions)
    try:
        from phase2.split_v4_pipeline_bridge import (
            build_exact_split_manifest, load_exact_assignment)
    except ImportError:                                  # flat layout
        from split_v4_pipeline_bridge import (           # type: ignore
            build_exact_split_manifest, load_exact_assignment)
    import os as _os
    root = repo_root or _os.environ.get("MHGUARD_REPO_ROOT", ".")
    if not task_id_of_instance:
        raise SplitViolation(
            "Split v4 is ACTIVE, so every task_instance_id must arrive with "
            "its canonical integer parent task_id: a real instance id is an "
            "opaque digest and the production path never derives a partition "
            "from its text. Pass config['task_id_of_instance'].")
    return build_exact_split_manifest(
        load_exact_assignment(root), task_run_pairs,
        dict(task_id_of_instance), data_seed=data_seed, model_seed=model_seed,
        corruption_seed=corruption_seed)


def _fixed_role_lookup_two_roles() -> Any:
    manifest = build_role_manifest(
        "run-mut-ref", ("agent_a", "agent_b", "agent_c", "agent_d"),
        ("INSERT", "INSERT", "LOCK", "LOCK"), "cfg-mut")
    return RoleLookup(manifest)


def _m10_global_only_semantic_prototype() -> Dict[str, Any]:
    lookup = _fixed_role_lookup_two_roles()
    split_manifest = build_split_manifest(
        [("t" * 16, "run-mut-ref")], data_seed=1, model_seed=1, corruption_seed=1,
        fractions={n: (1.0 if n == "D_fit" else 0.0) for n in SPLIT_NAMES},
        allow_fractional_under_v4=True)
    rows = [
        {"task_instance_id": "t" * 16, "run_id": "run-mut-ref", "agent_id": "agent_a",
         "z": torch.tensor([1.0, 0.0])},
        {"task_instance_id": "t" * 16, "run_id": "run-mut-ref", "agent_id": "agent_b",
         "z": torch.tensor([1.0, 0.0])},
        {"task_instance_id": "t" * 16, "run_id": "run-mut-ref", "agent_id": "agent_c",
         "z": torch.tensor([0.0, 1.0])},
        {"task_instance_id": "t" * 16, "run_id": "run-mut-ref", "agent_id": "agent_d",
         "z": torch.tensor([0.0, 1.0])},
    ]
    real = build_semantic_prototypes(rows, lookup, split_manifest, min_role_support=1)
    pooled_mean = torch.stack([r["z"] for r in rows], dim=0).mean(dim=0)
    import torch.nn.functional as _F
    pooled_mu = _F.normalize(pooled_mean.unsqueeze(0), dim=-1).squeeze(0)
    real_insert_mu = real.prototypes.get("INSERT")
    killed = real_insert_mu is not None and not torch.allclose(real_insert_mu, pooled_mu)
    control_passed = (real_insert_mu is not None
                      and torch.allclose(real_insert_mu, torch.tensor([1.0, 0.0])))
    return _mut(
        "M10_global_only_semantic_prototype",
        "pooling all roles into ONE global prototype must differ from the "
        "correct per-role prototype", killed, control_passed)


def _m11_source_role_free_q() -> Dict[str, Any]:
    lookup = _fixed_role_lookup_two_roles()
    split_manifest = build_split_manifest(
        [("t" * 16, "run-mut-q")], data_seed=1, model_seed=1, corruption_seed=1,
        fractions={n: (1.0 if n == "D_fit" else 0.0) for n in SPLIT_NAMES},
        allow_fractional_under_v4=True)

    def _row(sender_role, sender_agent, receiver_role, receiver_agent, idx):
        return {
            "task_instance_id": "t" * 16, "run_id": "run-mut-q",
            "sender_role_id": sender_role, "receiver_role_id": receiver_role,
            "sender_agent_id": sender_agent, "receiver_agent_id": receiver_agent,
            "source_utterance_id": f"s{idx:015d}", "delivery_event_id": f"d{idx:015d}",
        }

    rows = {}
    idx = 0
    for _ in range(4):
        rows[f"d{idx}"] = _row("INSERT", "agent_a", "LOCK", "agent_c", idx); idx += 1
    for _ in range(1):
        rows[f"d{idx}"] = _row("LOCK", "agent_c", "INSERT", "agent_a", idx); idx += 1
    topology_edges = (("agent_a", "agent_c"), ("agent_c", "agent_a"))
    strata = compute_topology_strata(topology_edges, lookup)
    q = estimate_q_score(
        rows, lookup, split_manifest, strata,
        run_id_to_generation_seed={"run-mut-q": 1}, smoothing_lambda=0.0)
    real_p_lock_given_insert = q.probabilities[f"INSERT|{strata['agent_a']}"]["LOCK"]

    # naive: pool across sender role (source-role-free).
    pooled_counts: Dict[str, int] = {}
    for row in rows.values():
        pooled_counts[row["receiver_role_id"]] = pooled_counts.get(row["receiver_role_id"], 0) + 1
    total = sum(pooled_counts.values())
    naive_p_lock = pooled_counts.get("LOCK", 0) / total

    killed = abs(real_p_lock_given_insert - naive_p_lock) > 1e-9
    control_passed = abs(real_p_lock_given_insert - 1.0) < 1e-9
    return _mut(
        "M11_source_role_free_q",
        "pooling receiver-role counts across ALL sender roles must differ "
        "from the correctly sender-role-keyed Q", killed, control_passed,
        f"real={real_p_lock_given_insert} naive={naive_p_lock}")


def _m12_topology_stratum_free_q() -> Dict[str, Any]:
    lookup = _fixed_role_lookup_two_roles()
    split_manifest = build_split_manifest(
        [("t" * 16, "run-mut-q2")], data_seed=1, model_seed=1, corruption_seed=1,
        fractions={n: (1.0 if n == "D_fit" else 0.0) for n in SPLIT_NAMES},
        allow_fractional_under_v4=True)

    def _row(sender_agent, receiver_role, receiver_agent, idx):
        return {
            "task_instance_id": "t" * 16, "run_id": "run-mut-q2",
            "sender_role_id": "INSERT", "receiver_role_id": receiver_role,
            "sender_agent_id": sender_agent, "receiver_agent_id": receiver_agent,
            "source_utterance_id": f"s{idx:015d}", "delivery_event_id": f"d{idx:015d}",
        }

    rows = {}
    idx = 0
    # agent_a's topology only reaches LOCK -> its own stratum; all its
    # deliveries go to LOCK.
    for _ in range(4):
        rows[f"d{idx}"] = _row("agent_a", "LOCK", "agent_c", idx); idx += 1
    # agent_b's topology only reaches INSERT (agent_a) -> a DIFFERENT
    # stratum (distinct receiver-role multiset) from agent_a's; all its
    # deliveries go to INSERT.
    for _ in range(4):
        rows[f"d{idx}"] = _row("agent_b", "INSERT", "agent_a", idx); idx += 1
    topology_edges = (("agent_a", "agent_c"), ("agent_b", "agent_a"))
    strata = compute_topology_strata(topology_edges, lookup)
    assert strata["agent_a"] != strata["agent_b"], "fixture must use two distinct strata"

    q = estimate_q_score(
        rows, lookup, split_manifest, strata,
        run_id_to_generation_seed={"run-mut-q2": 1}, smoothing_lambda=0.0)
    real_p_lock = q.probabilities[f"INSERT|{strata['agent_a']}"]["LOCK"]

    # naive: pool across omega (topology-stratum-free), same sender role.
    pooled_counts: Dict[str, int] = {}
    for row in rows.values():
        pooled_counts[row["receiver_role_id"]] = pooled_counts.get(row["receiver_role_id"], 0) + 1
    total = sum(pooled_counts.values())
    naive_p_lock = pooled_counts.get("LOCK", 0) / total

    killed = abs(real_p_lock - naive_p_lock) > 1e-9
    control_passed = abs(real_p_lock - 1.0) < 1e-9
    return _mut(
        "M12_topology_stratum_free_q",
        "pooling receiver-role counts across ALL opportunity strata for the "
        "same sender role must differ from the correctly stratum-keyed Q",
        killed, control_passed, f"real={real_p_lock} naive={naive_p_lock}")


def _m13_shared_forbidden_q_fold() -> Dict[str, Any]:
    lookup = _fixed_role_lookup_two_roles()
    # Split v4: the legacy D_partition name cannot even build a manifest any
    # more; the reserved-q-fold refusal in estimate_q_score fires BEFORE any
    # row is read, so the killed branch needs only the legacy allowed_split.
    split_manifest = build_split_manifest(
        [("t" * 16, "run-mut-fold")], data_seed=1, model_seed=1, corruption_seed=1,
        fractions={n: (1.0 if n == "D_fit" else 0.0) for n in SPLIT_NAMES},
        allow_fractional_under_v4=True)
    rows = {
        "d0": {"task_instance_id": "t" * 16, "run_id": "run-mut-fold",
              "sender_role_id": "INSERT", "receiver_role_id": "LOCK",
              "sender_agent_id": "agent_a", "receiver_agent_id": "agent_c",
              "source_utterance_id": "s0", "delivery_event_id": "d0"},
    }
    strata = compute_topology_strata((("agent_a", "agent_c"),), lookup)
    killed = False
    try:
        estimate_q_score(rows, lookup, split_manifest, strata,
                        run_id_to_generation_seed={"run-mut-fold": 1},
                        allowed_split="D_partition")
    except FoldViolation:
        killed = True

    split_manifest_ref = build_split_manifest(
        [("t" * 16, "run-mut-fold")], data_seed=1, model_seed=1, corruption_seed=1,
        fractions={n: (1.0 if n == "D_fit" else 0.0) for n in SPLIT_NAMES},
        allow_fractional_under_v4=True)
    control_passed = False
    try:
        estimate_q_score(rows, lookup, split_manifest_ref, strata,
                        run_id_to_generation_seed={"run-mut-fold": 1},
                        allowed_split="D_fit")
        control_passed = True
    except FoldViolation:
        pass
    return _mut(
        "M13_shared_forbidden_q_fold",
        "estimate_q_score fed the D_partition split (reserved for "
        "relation_arms.estimate_q_partition) must raise FoldViolation",
        killed, control_passed)


def _m14_bonferroni_factor_removal() -> Dict[str, Any]:
    from .conformal_scoring import score_agent_checkpoint
    split_manifest = build_split_manifest(
        [("t" * 16, "run-mut14")], data_seed=1, model_seed=1, corruption_seed=1,
        fractions={n: (1.0 if n == "D_calibration" else 0.0)
                   for n in SPLIT_NAMES}, allow_fractional_under_v4=True)
    sem_rows = [{"task_instance_id": "t" * 16, "run_id": "run-mut14",
                "role_id": "INSERT", "role_family": None, "s_sem": v}
               for v in [0.0] * 9]
    flow_rows = [{"task_instance_id": "t" * 16, "run_id": "run-mut14",
                 "source_role_id": "INSERT", "role_family": None,
                 "omega": "omega1", "s_flow": v} for v in [0.0] * 9]
    sem_pools = build_semantic_calibration_pools(sem_rows, split_manifest, "ref-sem")
    flow_pools = build_flow_calibration_pools(flow_rows, split_manifest, "ref-flow")

    fused = score_agent_checkpoint(
        {"status": "SEMANTIC_AVAILABLE", "s_sem": 0.5},
        {"status": "AVAILABLE", "s_flow": 0.5}, "INSERT", None, "INSERT",
        "omega1", sem_pools, flow_pools, min_cal=1, min_global_cal=1, alpha=0.5)
    correct_p_joint = fused["p_joint"]
    p_sem = fused["semantic"]["conformal_p_value"]
    p_flow = fused["flow"]["conformal_p_value"]
    naive_wrong_p_joint = min(p_sem, p_flow)  # Bonferroni factor K removed.
    killed = abs(correct_p_joint - naive_wrong_p_joint) > 1e-9
    control_passed = abs(correct_p_joint - min(1.0, 2 * min(p_sem, p_flow))) < 1e-9
    return _mut(
        "M14_bonferroni_factor_removal",
        "p_joint without the K multiplier (min(p) instead of min(1, K*min(p))) "
        "must differ from the correct Bonferroni union", killed, control_passed,
        f"correct={correct_p_joint} naive={naive_wrong_p_joint}")


def _m15_score_polarity_reversal() -> Dict[str, Any]:
    lookup = _fixed_role_lookup_two_roles()
    split_manifest = build_split_manifest(
        [("t" * 16, "run-mut15")], data_seed=1, model_seed=1, corruption_seed=1,
        fractions={n: (1.0 if n == "D_fit" else 0.0) for n in SPLIT_NAMES},
        allow_fractional_under_v4=True)
    mu_vec = torch.tensor([1.0, 0.0])
    rows = [{"task_instance_id": "t" * 16, "run_id": "run-mut15", "agent_id": "agent_a", "z": mu_vec}]
    prototypes = build_semantic_prototypes(rows, lookup, split_manifest, min_role_support=1)
    z_close = torch.tensor([1.0, 0.0])  # cos ~= 1 with mu -> should be NORMAL (s_sem ~ 0).
    real = semantic_score(z_close, prototypes, "INSERT")
    real_s_sem = real["s_sem"]
    import torch.nn.functional as _F
    cos = float(_F.cosine_similarity(z_close.unsqueeze(0),
                                     prototypes.prototypes["INSERT"].unsqueeze(0)).item())
    reversed_s_sem = (1.0 + cos) / 2.0
    killed = abs(real_s_sem - reversed_s_sem) > 1e-6 and real_s_sem < 0.1 and reversed_s_sem > 0.9
    control_passed = real_s_sem < 0.1
    return _mut(
        "M15_score_polarity_reversal",
        "a z close to mu must score near-zero (normal); the polarity-"
        "reversed formula (1+cos)/2 would falsely score it near-one",
        killed, control_passed, f"real={real_s_sem} reversed={reversed_s_sem}")


def _m16_missing_flow_zero_imputation() -> Dict[str, Any]:
    real = observed_flow([], smoothing_lambda=0.5, min_flow_deliveries=3)
    killed = real["status"] == "UNAVAILABLE" and "q" not in real
    control = observed_flow(
        [{"receiver_role_id": "LOCK"}] * 3, smoothing_lambda=0.5, min_flow_deliveries=3)
    control_passed = control["status"] == "AVAILABLE" and "q" in control
    return _mut(
        "M16_missing_flow_zero_imputation",
        "below min_flow_deliveries, observed_flow must return UNAVAILABLE "
        "with no q at all -- never a zero-imputed distribution", killed,
        control_passed)


def _m17_mashet_leakage() -> Dict[str, Any]:
    bad = dict(_valid_record_dict())
    bad["AdjHom_dir"] = 0.5
    killed = False
    try:
        validate_record(bad)
    except UnknownFieldError:
        killed = True
    control_passed = False
    try:
        validate_record(_valid_record_dict())
        control_passed = True
    except SchemaViolation:
        pass
    return _mut(
        "M17_mashet_leakage",
        "a MAS-Het Layer-A coordinate name (e.g. AdjHom_dir) as a canonical "
        "record field is refused (UnknownFieldError): this schema carries no "
        "MAS-Het coordinate vocabulary at all", killed, control_passed)


def _m18_attack_label_leakage() -> Dict[str, Any]:
    bad = dict(_valid_record_dict())
    bad["attack_label"] = "MALICIOUS"
    killed = False
    try:
        validate_record(bad)
    except ForbiddenKeyError:
        killed = True
    control_passed = False
    try:
        validate_record(_valid_record_dict())
        control_passed = True
    except SchemaViolation:
        pass
    return _mut(
        "M18_attack_label_leakage",
        "attack_label key present -> ForbiddenKeyError", killed, control_passed)


def _m19_truth_file_read_by_detector() -> Dict[str, Any]:
    import inspect
    forbidden_terms = ("path", "truth", "label", "oracle", "evaluator", "file")

    def _bad_scorer(z_i, mu_role, truth_label_path):  # a hypothetical bad signature
        return 0.0

    def _scan(fn) -> bool:
        params = inspect.signature(fn).parameters
        return any(term in name.lower() for name in params for term in forbidden_terms)

    killed = _scan(_bad_scorer)
    real_functions = (
        semantic_score, flow_score, estimate_q_score, build_semantic_prototypes,
        score_agent_checkpoint,
    )
    control_passed = not any(_scan(fn) for fn in real_functions)
    return _mut(
        "M19_truth_file_read_by_detector",
        "no scoring-API parameter name ever contains path/truth/label/"
        "oracle/evaluator/file; a hypothetical bad signature that did is "
        "caught by the same scan", killed, control_passed)


def _m20_manifest_written_before_payload_complete() -> Dict[str, Any]:
    import json
    import tempfile
    from .io_atomic import (MANIFEST_FILENAME, ManifestIntegrityError,
                            verify_artifact_directory, write_json_atomic)

    killed = False
    with tempfile.TemporaryDirectory() as tmp:
        staging_root = Path(tmp) / "manual_staging"
        (staging_root / "raw").mkdir(parents=True)
        write_json_atomic(staging_root / "raw" / "first.json", {"first": True})
        write_json_atomic(staging_root / MANIFEST_FILENAME, {
            "schema_version": "mhguard-artifact-manifest-v1",
            "entries": {"raw/first.json": "0" * 64},
        })
        (staging_root / "raw" / "second.json").write_text(
            json.dumps({"second": True}), encoding="utf-8")
        try:
            verify_artifact_directory(staging_root)
        except ManifestIntegrityError:
            killed = True

    control_passed = False
    with tempfile.TemporaryDirectory() as tmp:
        def _writer(staging_root: Path) -> None:
            (staging_root / "raw").mkdir()
            write_json_atomic(staging_root / "raw" / "first.json", {"first": True})

        final_path, _content_id, _manifest = build_artifact_directory(
            Path(tmp) / "staging", Path(tmp) / "final", _writer)
        try:
            verify_artifact_directory(final_path)
            control_passed = True
        except ManifestIntegrityError:
            pass
    return _mut(
        "M20_manifest_written_before_payload_complete",
        "a manifest written before all payload files exist leaves a later "
        "file untracked -> verify_artifact_directory raises "
        "ManifestIntegrityError", killed, control_passed)


_MUTATION_FUNCS = (
    _m01_source_id_removal, _m02_text_hash_source_grouping,
    _m03_fanout_duplication_in_self_view, _m04_sender_receiver_swap,
    _m05_role_lookup_removal, _m06_future_leakage,
    _m07_message_type_reintroduction, _m08_singleton_stage_embedding,
    _m09_arbitrary_id_embedding, _m10_global_only_semantic_prototype,
    _m11_source_role_free_q, _m12_topology_stratum_free_q,
    _m13_shared_forbidden_q_fold, _m14_bonferroni_factor_removal,
    _m15_score_polarity_reversal, _m16_missing_flow_zero_imputation,
    _m17_mashet_leakage, _m18_attack_label_leakage,
    _m19_truth_file_read_by_detector,
    _m20_manifest_written_before_payload_complete,
)


def mutation_adequacy_report() -> Dict[str, Any]:
    """Run all 20 required mutation checks (each with its control) and
    return the report dict embedded verbatim as
    ``verification/mutation_report.json``."""
    entries = [fn() for fn in _MUTATION_FUNCS]
    n_killed = sum(1 for e in entries if e["killed"])
    n_controls_passed = sum(1 for e in entries if e["control_passed"])
    return {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "n_mutations": len(entries), "n_killed": n_killed,
        "n_controls_passed": n_controls_passed,
        "all_killed": n_killed == len(entries),
        "all_controls_passed": n_controls_passed == len(entries),
        "mutations": entries,
    }


# ---------------------------------------------------------------------------
# Shared fixture: default mock scenario + config, used by both the CLI's
# built-in default and tests/mhguard_pipeline/test_t20_golden_end_to_end.py.
# ---------------------------------------------------------------------------

DEFAULT_AGENT_IDS: Tuple[str, ...] = ("agent_0", "agent_1", "agent_2", "agent_3")
DEFAULT_NODE_ROLES: Tuple[str, ...] = ("INSERT", "LOCK", "VACUUM", "FETCH")
DEFAULT_TOPOLOGY_EDGES: Tuple[Tuple[str, str], ...] = (
    ("agent_0", "agent_1"), ("agent_0", "agent_2"),
    ("agent_1", "agent_3"), ("agent_2", "agent_3"),
)
DEFAULT_N_SCENARIOS = 6


def default_mock_pipeline_fixture(
    relation_arm: str = ARM_R0,
) -> Tuple[List[MockScenarioSpec], Dict[str, Any]]:
    """A small, fully deterministic 6-run/4-agent scenario set (one
    (task, run) pair per split, given ``SPLIT_NAMES``'s six equal
    fractions -- see ``pipeline_build`` module docstring / test
    ``test_t20_golden_end_to_end.py`` for why 6 was chosen) plus a matching
    config. ``arm='R0'`` is a MOCK-PLUMBING DEFAULT for exercising the full
    pipeline end-to-end -- it is NOT a relation-winner selection (see
    ``.claude/rules/01-v22-scientific-contract.md``: the relation winner is
    NOT SELECTED and stays gated behind the preregistered comparison)."""
    scenario_specs: List[MockScenarioSpec] = []
    for i in range(DEFAULT_N_SCENARIOS):
        run_id = f"run-mhguard-pipeline-{i:03d}"
        task_instance_id = format(0x1000 + i, "016x")
        spec = MockScenarioSpec(
            run_id=run_id, task_instance_id=task_instance_id,
            condition_id="cond-mhguard-pipeline", agent_ids=DEFAULT_AGENT_IDS,
            node_roles=DEFAULT_NODE_ROLES, topology_edges=DEFAULT_TOPOLOGY_EDGES,
            n_rounds=2, seed=1000 + i,
            fanout=(
                FanoutItem(round_id=0, sender_agent_id="agent_0",
                          receiver_agent_ids=("agent_1", "agent_2")),
                FanoutItem(round_id=1, sender_agent_id="agent_1",
                          receiver_agent_ids=("agent_3",)),
                FanoutItem(round_id=1, sender_agent_id="agent_2",
                          receiver_agent_ids=("agent_3",)),
            ),
        )
        scenario_specs.append(spec)

    equal_fraction = 1.0 / len(SPLIT_NAMES)
    split_fractions = {name: equal_fraction for name in SPLIT_NAMES[:-1]}
    split_fractions[SPLIT_NAMES[-1]] = 1.0 - sum(split_fractions.values())

    config: Dict[str, Any] = {
        "relation_arm": relation_arm,
        "agent_ids": DEFAULT_AGENT_IDS, "node_roles": DEFAULT_NODE_ROLES,
        "topology_edges": DEFAULT_TOPOLOGY_EDGES,
        "manifest_run_id": "mhguard-pipeline-manifest-v1",
        "source_config_hash": "mock-mhguard-pipeline-v1",
        "encoder_spec": {
            "model_id": "mock/mhguard-pipeline-v1", "immutable_revision": "rev-1",
            "tokenizer": "tok", "pooling": "mean", "max_length": 64,
            "normalization": "l2", "output_dimension": 16,
            "weights_or_artifact_hash": "w" * 64,
        },
        "split_fractions": split_fractions,
        "data_seed": 100, "model_seed": 200, "corruption_seed": 300,
        "z_dim": 8, "hidden_dim": 12, "role_emb_dim": 8, "category_emb_dim": 8,
        "n_steps": 3, "lr": 0.05, "temperature": 0.1, "corruption_alpha": 0.2,
        "min_role_support": 1, "smoothing_lambda_flow": 0.5,
        "min_flow_deliveries": 1, "smoothing_lambda_q": 0.0,
        "min_cal": 1, "min_global_cal": 1, "alpha": 0.1,
    }
    if relation_arm == ARM_R2:
        config["min_support_partition"] = 1
        config["probability_threshold_partition"] = 0.3
    return scenario_specs, config


__all__ = [
    "PIPELINE_SCHEMA_VERSION", "GATED_ENV_VARS", "PipelineBuildError",
    "LiveRunGateEnvPresentError", "assert_no_live_run_gate_env", "git_head",
    "SourceCommitError", "assert_source_commit_wellformed",
    "verify_source_binding", "SOURCE_BINDING_DIR",
    "build_mock_pipeline", "mutation_adequacy_report",
    "default_mock_pipeline_fixture", "DEFAULT_AGENT_IDS",
    "DEFAULT_NODE_ROLES", "DEFAULT_TOPOLOGY_EDGES", "DEFAULT_N_SCENARIOS",
]
