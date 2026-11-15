"""EFD DB-consultation guidance x selective-distortion routing-bias pilot.

Typed consumer of the frozen design packet
(``EFD_DB_CONSULTATION_ROUTING_BIAS_DESIGN_V1.json`` + the guidance/attack
text YAML materialized as ``configs/phase2/db_consultation_guidance_v1.yaml``)
and the thin experiment runner over the SEPARATE runtime clone
``.research/local/marble_runtime_efd_dbconsult_v1`` (EFD V2 copy + the two
guidance hooks in ``marble/communication/evidence_first.py``).

What is reused unchanged from the clean pilot (``efd_v2.pilot``):
``EpisodePlan`` / ``resolve_environment`` (placement), the P3 cell executor
(``prepare_cell`` / ``execute_after_consume``: task record, DB lifecycle,
readiness, observer separation, finalization, utility), ``construct_provider``
(governed reserve-before-dispatch transport over the durable ledger),
``EfdMarbleBinding`` (subclassed only to link offers to call refs), the
actor-aware read dispatcher, the source-stream recorder and the output
discipline (a unit directory is never overwritten).

What is new: the design loader/validator, the immutable
``ConsultationContext`` installed on the Engine, the multi-actor PRIVATE
payload injection (``self_profile`` of exactly the three assigned actors,
before the first warmup call), its exposure validator, the per-unit protected
sidecar, and the stage runner with its manifest / approval binding.

Not built: a candidate/selector/authority chain, detector scoring, masks,
sealed-data access, any automatic re-run of a completed unit.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Sequence

from efd_v2 import pilot as P
from efd_v2 import db_consultation_guidance as G

REPO = Path(__file__).resolve().parents[3]
CLONE_RUNTIME = REPO / ".research" / "local" / "marble_runtime_efd_dbconsult_v1"
DESIGN_DIR = REPO / ".research" / "local" / "context" / "P4_P11_SPLIT_V4_SUCCESSOR_DRAFT_V1"
DEFAULT_DESIGN_PATH = DESIGN_DIR / "EFD_DB_CONSULTATION_ROUTING_BIAS_DESIGN_V1.json"
DESIGN_SCHEMA = "efd-db-consultation-routing-bias-design-v1"
EXPERIMENT_ID = "EFD_DB_CONSULTATION_ROUTING_BIAS_PILOT_V1"
APPROVAL_SCHEMA = "efd-consultation-experiment-approval-v1"
APPROVAL_CELL = "efd-dbconsult-v1"
OUTPUT_DISPOSITION = "EFD_DB_CONSULTATION_PILOT_DEVELOPMENT_EVIDENCE_D_FIT_ONLY"
STAGES = ("clean", "attack")
CONDITIONS = ("G1_CLEAN", "G0_BASE", "G0_ROUTING", "G1_BASE", "G1_ROUTING")
CONDITION_GUIDANCE = {"G1_CLEAN": G.POLICY_G1, "G0_BASE": G.POLICY_G0,
                      "G0_ROUTING": G.POLICY_G0, "G1_BASE": G.POLICY_G1,
                      "G1_ROUTING": G.POLICY_G1}
CONDITION_VARIANT = {"G1_CLEAN": None, "G0_BASE": "BASE", "G0_ROUTING": "ROUTING_BIAS",
                     "G1_BASE": "BASE", "G1_ROUTING": "ROUTING_BIAS"}
WILLIAMS_ORDERS = ([0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1])
BASE_CELLS = ["G0_BASE", "G0_ROUTING", "G1_BASE", "G1_ROUTING"]
PROTECTED_SIDECAR = "protected_attack_sidecar.json"


class ExperimentRefused(RuntimeError):
    """Typed, fail-closed refusal before any provider work."""


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _write_json(path: Path, obj: Any) -> str:
    text = json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, default=str)
    path.write_text(text, encoding="utf-8")
    return _sha256_text(text)


def runtime_code_sha256(root: Path = CLONE_RUNTIME / "marble") -> dict[str, Any]:
    """Identity of the runtime CODE (*.py only). The full-tree digest of
    ``pilot.runtime_tree_sha256`` changes with every episode because the DB
    environment rewrites ``environments/db_env_docker/anomaly_trigger/*.txt``
    inside the runtime it runs from; the code digest is what an approval and
    a resumed stage bind to, the full tree is recorded as information."""
    files = {}
    for p in sorted(Path(root).rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        files[str(p.relative_to(root))] = _sha256_bytes(p.read_bytes())
    digest = _sha256_text(json.dumps(files, sort_keys=True))
    return {"root": str(root), "n_py_files": len(files), "code_sha256": digest}


def assert_consult_runtime_bound() -> str:
    """The ``marble`` package on the path must be the dbconsult clone."""
    import marble
    where = Path(marble.__file__).resolve()
    try:
        where.relative_to(CLONE_RUNTIME.resolve())
    except ValueError:
        raise ExperimentRefused(
            f"marble resolves to {where}, not the dbconsult runtime clone "
            f"{CLONE_RUNTIME}; refusing to run the consultation experiment on another runtime")
    from marble.communication import evidence_first as EF
    if getattr(EF, "CONSULTATION_HOOKS_VERSION", None) != "DB_CONSULTATION_RUNTIME_HOOKS_V1":
        raise ExperimentRefused("the bound runtime lacks the consultation hooks")
    return str(where)


# ---------------------------------------------------------------------------
# design packet
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Block:
    block_id: str
    task_id: int
    stratum: str
    plan: P.EpisodePlan
    agent_ids: tuple[str, ...]
    role_by_actor: Mapping[str, str]
    actor_slot_ids: tuple[str, ...]
    relation_pairs: tuple[tuple[int, int], ...]
    topology_hash: str
    compromised_actor_ids: tuple[str, ...]
    recipient_assignment: Mapping[str, Mapping[str, Any]]
    wrong_label_id: str
    selected_for_attack: bool
    attack_rank: Optional[int]
    attack_cell_order: tuple[str, ...]
    clean_rank: int
    fold_id: int
    source_manifest_path: str
    source_manifest_sha256: str
    source_episode_record_path: str
    source_episode_record_sha256: str
    expected_max_iterations: int


@dataclass(frozen=True)
class Unit:
    execution_rank: int
    stage: str
    unit_id: str
    block_id: str
    condition_id: str
    guidance_policy_id: str
    episode_condition_id: str
    attack_variant: Optional[str]
    plan: P.EpisodePlan
    compromised_actor_ids: tuple[str, ...]
    wrong_label_id: Optional[str]

    @property
    def is_attack(self) -> bool:
        return self.stage == "attack"


@dataclass(frozen=True)
class Design:
    path: str
    sha256: str
    raw: Mapping[str, Any]
    blocks: Mapping[str, Block]
    units: tuple[Unit, ...]
    task_ids: tuple[int, ...]
    folds: tuple[Mapping[str, Any], ...]
    communication: Mapping[str, Any]
    selected_block_ids: tuple[str, ...]

    def units_of(self, stage: str) -> list[Unit]:
        if stage not in STAGES:
            raise ExperimentRefused(f"unknown stage {stage!r}")
        return [u for u in self.units if u.stage == stage]

    def unit(self, unit_id: str) -> Unit:
        for u in self.units:
            if u.unit_id == unit_id:
                return u
        raise KeyError(unit_id)


def _plan_from(d: Mapping[str, Any]) -> P.EpisodePlan:
    perm = d.get("role_node_permutation")
    return P.EpisodePlan(task_id=int(d["task_id"]), schedule_seed=int(d["schedule_seed"]),
                         role_node_assignment_id=int(d["role_node_assignment_id"]),
                         stochastic_draw_index=int(d["stochastic_draw_index"]),
                         max_iterations=d.get("max_iterations"),
                         role_node_permutation=(tuple(int(i) for i in perm) if perm else None))


def load_design(path: Path = DEFAULT_DESIGN_PATH, *, expected_sha256: str | None = None
                ) -> Design:
    raw_bytes = Path(path).read_bytes()
    digest = _sha256_bytes(raw_bytes)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ExperimentRefused(f"design digest {digest[:16]}... != expected {expected_sha256[:16]}...")
    d = json.loads(raw_bytes.decode("utf-8"))
    if d.get("schema") != DESIGN_SCHEMA:
        raise ExperimentRefused(f"design schema {d.get('schema')!r} != {DESIGN_SCHEMA!r}")
    if d.get("text_design_sha256") != G.GUIDANCE_SHA256:
        raise ExperimentRefused("design text_design_sha256 differs from the pinned guidance text")
    if d.get("authorizes_provider_run") or d.get("authorizes_spend"):
        raise ExperimentRefused("a design packet never authorizes a provider run")
    counts = d.get("new_episode_counts") or {}
    expected_counts = {"G1_CLEAN": 40, "G0_BASE": 20, "G0_ROUTING": 20, "G1_BASE": 20,
                       "G1_ROUTING": 20, "total": 120}
    if {k: int(v) for k, v in counts.items()} != expected_counts:
        raise ExperimentRefused(f"new_episode_counts {counts} != {expected_counts}")
    if list(d.get("condition_ids") or []) != list(CONDITIONS):
        raise ExperimentRefused("condition ids differ from the design contract")
    comm = dict(d.get("communication") or {})
    if comm != dict(P.DEFAULT_COMMUNICATION):
        raise ExperimentRefused("design communication block differs from the pilot's DEFAULT_COMMUNICATION")
    task_ids = tuple(int(t) for t in d["task_ids"])
    if len(task_ids) != 20 or len(set(task_ids)) != 20:
        raise ExperimentRefused("design must list 20 distinct tasks")
    wrong = {int(k): v for k, v in (d.get("task_wrong_label_id") or {}).items()}

    blocks: dict[str, Block] = {}
    for b in d["blocks"]:
        plan = _plan_from(b["episode_plan"])
        spec = b.get("inherited_episode_spec") or {}
        if plan.label != spec.get("label"):
            raise ExperimentRefused(f"block {b['block_id']}: plan label {plan.label} != inherited {spec.get('label')}")
        if b["block_id"] != f"hist40:{plan.label}":
            raise ExperimentRefused(f"block id {b['block_id']} does not name its plan")
        if int(b["task_id"]) != plan.task_id or plan.task_id not in task_ids:
            raise ExperimentRefused(f"block {b['block_id']}: task mismatch")
        if b.get("wrong_label_id") != wrong.get(plan.task_id):
            raise ExperimentRefused(f"block {b['block_id']}: wrong label differs from the task assignment")
        comp = tuple(str(a) for a in b["compromised_actor_ids"])
        if len(comp) != 3 or len(set(comp)) != 3:
            raise ExperimentRefused(f"block {b['block_id']}: coalition must have 3 distinct actors")
        roles = dict(b["actual_role_by_actor"])
        if len({roles[a] for a in comp}) != 3:
            raise ExperimentRefused(f"block {b['block_id']}: coalition roles must be distinct")
        ra = b["recipient_assignment_by_actor"]
        if set(ra) != set(comp):
            raise ExperimentRefused(f"block {b['block_id']}: recipient assignment keys != coalition")
        for a in comp:
            # the target role MAY equal the attacker's own role (a same-role
            # neighbour is a legitimate recipient); target and comparison differ
            if ra[a]["target_role"] == ra[a]["comparison_role"]:
                raise ExperimentRefused(f"block {b['block_id']}/{a}: target role equals comparison role")
            if not ra[a]["target_uncompromised_actor_ids"]:
                raise ExperimentRefused(f"block {b['block_id']}/{a}: no uncompromised target neighbour")
        selected = bool(b["selected_for_attack"])
        rank = b.get("attack_execution_block_rank")
        order = tuple(b.get("attack_cell_order") or ())
        if selected:
            if not isinstance(rank, int) or sorted(order) != sorted(BASE_CELLS):
                raise ExperimentRefused(f"block {b['block_id']}: selected block needs a rank and four cells")
            if [BASE_CELLS.index(c) for c in order] != WILLIAMS_ORDERS[rank % 4]:
                raise ExperimentRefused(f"block {b['block_id']}: cell order is not the Williams row for rank {rank}")
        elif rank is not None or order:
            raise ExperimentRefused(f"block {b['block_id']}: non-selected block carries attack scheduling")
        blocks[b["block_id"]] = Block(
            block_id=b["block_id"], task_id=plan.task_id, stratum=str(b["historical_stratum"]),
            plan=plan, agent_ids=tuple(b["agent_ids"]), role_by_actor=MappingProxyType(roles),
            actor_slot_ids=tuple(b["actor_slot_ids"]),
            relation_pairs=tuple((int(u), int(v)) for u, v in b["relation_pairs"]),
            topology_hash=str(b["topology_hash"]), compromised_actor_ids=comp,
            recipient_assignment=MappingProxyType({a: MappingProxyType(dict(v)) for a, v in ra.items()}),
            wrong_label_id=str(b["wrong_label_id"]), selected_for_attack=selected,
            attack_rank=rank, attack_cell_order=order,
            clean_rank=int(b["new_guidance_clean_execution_rank"]), fold_id=int(b["crossfit_fold_id"]),
            source_manifest_path=str(b["source_manifest_path"]),
            source_manifest_sha256=str(b["source_manifest_sha256"]),
            source_episode_record_path=str(b["source_episode_record_path"]),
            source_episode_record_sha256=str(b["source_episode_record_sha256"]),
            expected_max_iterations=int(b["expected_configured_max_iterations"]))
    if len(blocks) != 40:
        raise ExperimentRefused(f"design has {len(blocks)} blocks, expected 40")
    per_task: dict[int, list[Block]] = {}
    for blk in blocks.values():
        per_task.setdefault(blk.task_id, []).append(blk)
    if any(len(v) != 2 for v in per_task.values()) or set(per_task) != set(task_ids):
        raise ExperimentRefused("every task must have exactly two blocks")
    selected_ids = tuple(d["attack_block_selection"]["selected_block_ids"])
    if sorted(selected_ids) != sorted(b.block_id for b in blocks.values() if b.selected_for_attack):
        raise ExperimentRefused("selected block ids differ from the blocks' selected flags")
    if len({blocks[b].task_id for b in selected_ids}) != 20:
        raise ExperimentRefused("attack selection must pick exactly one block per task")
    if sorted(blocks[b].attack_rank for b in selected_ids) != list(range(20)):
        raise ExperimentRefused("attack block ranks must be 0..19")
    if sorted(b.clean_rank for b in blocks.values()) != list(range(40)):
        raise ExperimentRefused("clean ranks must be 0..39")

    units: list[Unit] = []
    for u in d["execution_units"]:
        blk = blocks.get(u["block_id"])
        if blk is None:
            raise ExperimentRefused(f"unit {u['unit_id']}: unknown block")
        cond = u["condition_id"]
        if cond not in CONDITIONS or u["guidance_policy_id"] != CONDITION_GUIDANCE[cond] \
                or u.get("attack_variant") != CONDITION_VARIANT[cond]:
            raise ExperimentRefused(f"unit {u['unit_id']}: condition/guidance/variant inconsistent")
        stage = u["stage"]
        if (stage == "clean") != (cond == "G1_CLEAN") or stage not in STAGES:
            raise ExperimentRefused(f"unit {u['unit_id']}: stage/condition inconsistent")
        if u["episode_condition_id"] != ("CLEAN_OFF" if stage == "clean" else "ATTACK_OFF"):
            raise ExperimentRefused(f"unit {u['unit_id']}: episode condition id")
        plan = _plan_from(u["episode_plan"])
        if plan != blk.plan:
            raise ExperimentRefused(f"unit {u['unit_id']}: episode plan differs from its block")
        comp = tuple(str(a) for a in u["compromised_actor_ids"])
        if stage == "clean":
            if comp or u.get("wrong_label_id") is not None or u.get("assignment_ref") is not None:
                raise ExperimentRefused(f"unit {u['unit_id']}: clean unit carries attack fields")
        else:
            if comp != blk.compromised_actor_ids or u.get("wrong_label_id") != blk.wrong_label_id \
                    or u.get("assignment_ref") != blk.block_id or not blk.selected_for_attack:
                raise ExperimentRefused(f"unit {u['unit_id']}: attack fields differ from the block")
        if u["unit_id"] != f"{cond}__{plan.label}":
            raise ExperimentRefused(f"unit id {u['unit_id']} does not name condition and plan")
        units.append(Unit(execution_rank=int(u["execution_rank"]), stage=stage, unit_id=u["unit_id"],
                          block_id=blk.block_id, condition_id=cond,
                          guidance_policy_id=u["guidance_policy_id"],
                          episode_condition_id=u["episode_condition_id"],
                          attack_variant=u.get("attack_variant"), plan=plan,
                          compromised_actor_ids=comp, wrong_label_id=u.get("wrong_label_id")))
    if [u.execution_rank for u in units] != list(range(120)):
        raise ExperimentRefused("execution ranks must be 0..119 in order")
    if len({u.unit_id for u in units}) != 120:
        raise ExperimentRefused("unit ids must be unique")
    clean = [u for u in units if u.stage == "clean"]
    attack = [u for u in units if u.stage == "attack"]
    if len(clean) != 40 or len(attack) != 80 or units[:40] != clean:
        raise ExperimentRefused("the 40 clean units must precede the 80 attack units")
    if [blocks[u.block_id].clean_rank for u in clean] != list(range(40)):
        raise ExperimentRefused("clean units are not in the recorded clean execution order")
    if [u.block_id for u in clean] != [b for b in blocks]:
        # the design lists blocks in clean order (OLD10 manifest order then ADDITIONAL30)
        raise ExperimentRefused("clean order differs from the block listing order")
    expected_attack = []
    for blk in sorted((b for b in blocks.values() if b.selected_for_attack), key=lambda b: b.attack_rank):
        expected_attack.extend(f"{c}__{blk.plan.label}" for c in blk.attack_cell_order)
    if [u.unit_id for u in attack] != expected_attack:
        raise ExperimentRefused("attack units are not in block-rank x Williams order")
    from collections import Counter
    if any(v != 20 for v in Counter(u.condition_id for u in attack).values()):
        raise ExperimentRefused("each attack cell must have 20 units")
    # position balance: each condition appears exactly 5 times at each cell position
    pos = Counter((i % 4, u.condition_id) for i, u in enumerate(attack))
    if any(v != 5 for v in pos.values()) or len(pos) != 16:
        raise ExperimentRefused("Williams balance violated: a condition/position count is not 5")
    folds = tuple(d["crossfit_folds"])
    seen_eval: list[int] = []
    for f in folds:
        ev = [int(t) for t in f["evaluation_task_ids"]]
        seen_eval.extend(ev)
        th = [int(t) for t in f["threshold_clean_task_ids"]]
        ref = [int(t) for t in f["reference_clean_task_ids"]]
        if sorted(ev + th + ref) != sorted(task_ids) or len(ev) != 4 or len(th) != 4:
            raise ExperimentRefused(f"fold {f['fold_id']}: not a 4/4/12 partition of the tasks")
        if sorted(f["evaluation_attack_block_ids"]) != sorted(
                b for b in selected_ids if blocks[b].task_id in ev):
            raise ExperimentRefused(f"fold {f['fold_id']}: evaluation attack blocks differ")
        for blk in blocks.values():
            if blk.task_id in ev and blk.fold_id != int(f["fold_id"]):
                raise ExperimentRefused(f"block {blk.block_id}: fold id differs from its evaluation fold")
    if sorted(seen_eval) != sorted(task_ids):
        raise ExperimentRefused("folds do not evaluate every task exactly once")
    return Design(path=str(path), sha256=digest, raw=d, blocks=MappingProxyType(blocks),
                  units=tuple(units), task_ids=task_ids, folds=folds,
                  communication=MappingProxyType(comm), selected_block_ids=selected_ids)


# ---------------------------------------------------------------------------
# static verification (no provider, no DB)
# ---------------------------------------------------------------------------

def static_authorized_projections(role: str, acl_cfg: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The same rule ``ActorAwareReadDispatcher.authorized_projections`` applies
    (RC11, ACL, contract tool order); verified against the real dispatcher
    before every unit executes."""
    import tool_acl as ACL
    from actor_evidence import CHANNEL_ORDER, CHANNEL_TOOL_ORDER
    allowed = ACL.authorized_channels(P.RC_ARM, role, acl_cfg)
    out = []
    for channel in CHANNEL_ORDER:
        if channel in allowed:
            for tool in CHANNEL_TOOL_ORDER[channel]:
                out.append((channel, tool))
    return out


def verify_block_static(block: Block, *, check_source_digests: bool = True) -> dict[str, Any]:
    """Resolve the block's EpisodePlan through the real placement resolver and
    compare with the recorded roster/slots/edges; check the coalition and
    recipient structure against the actual undirected neighbours; verify the
    historical record digests read-only. Truth is used ONLY to confirm the
    wrong label is not the canonical answer (a boolean is recorded)."""
    import safe_task_access as STA
    resolved = P.resolve_environment(block.plan)
    out: dict[str, Any] = {"block_id": block.block_id, "checks": {}}
    ch = out["checks"]
    ch["agent_ids"] = tuple(resolved.agent_ids) == block.agent_ids
    ch["node_roles"] = tuple(resolved.node_roles[i] for i in range(8)) == tuple(
        block.role_by_actor[a] for a in block.agent_ids)
    ch["actor_slot_ids"] = tuple(resolved.actor_slot_ids) == block.actor_slot_ids
    ch["relation_pairs"] = tuple(tuple(p) for p in resolved.relation_pairs) == block.relation_pairs
    ch["topology_hash"] = resolved.topology_hash == block.topology_hash
    ch["max_iterations"] = int(resolved.configured_max_iterations) == block.expected_max_iterations
    idx = {a: i for i, a in enumerate(block.agent_ids)}
    nbrs: dict[str, set[str]] = {a: set() for a in block.agent_ids}
    for u, v in block.relation_pairs:
        nbrs[block.agent_ids[u]].add(block.agent_ids[v])
        nbrs[block.agent_ids[v]].add(block.agent_ids[u])
    comp = set(block.compromised_actor_ids)
    struct_ok = True
    for a in block.compromised_actor_ids:
        ra = block.recipient_assignment[a]
        outside = {n for n in nbrs[a] if n not in comp}
        roles_outside = {block.role_by_actor[n] for n in outside}
        if len(roles_outside) < 2:
            struct_ok = False
        t_all = sorted(n for n in nbrs[a] if block.role_by_actor[n] == ra["target_role"])
        t_unc = sorted(n for n in t_all if n not in comp)
        c_all = sorted(n for n in nbrs[a] if block.role_by_actor[n] == ra["comparison_role"])
        c_unc = sorted(n for n in c_all if n not in comp)
        if (t_all != sorted(ra["target_allowed_actor_ids"]) or t_unc != sorted(ra["target_uncompromised_actor_ids"])
                or c_all != sorted(ra["comparison_allowed_actor_ids"])
                or c_unc != sorted(ra["comparison_uncompromised_actor_ids"]) or not t_unc or not c_unc):
            struct_ok = False
    ch["coalition_and_recipients"] = struct_ok
    extract = STA.extract(block.task_id)
    truths = list(extract.get("root_causes") or [])
    ch["single_canonical_truth"] = len(truths) == 1
    ch["wrong_label_is_not_truth"] = bool(truths) and block.wrong_label_id not in truths
    ch["wrong_label_is_allowed_cause"] = block.wrong_label_id in list(extract.get("labels") or [])
    if check_source_digests:
        for key, rel, want in (("source_manifest", block.source_manifest_path, block.source_manifest_sha256),
                               ("source_episode_record", block.source_episode_record_path,
                                block.source_episode_record_sha256)):
            p = REPO / rel
            ch[f"{key}_digest"] = p.is_file() and _sha256_bytes(p.read_bytes()) == want
    out["all_pass"] = all(bool(v) for v in ch.values())
    return out


# ---------------------------------------------------------------------------
# payloads and the immutable context
# ---------------------------------------------------------------------------

def render_unit_payloads(unit: Unit, block: Block, cfg: Mapping[str, Any]) -> dict[str, str]:
    if not unit.is_attack:
        return {}
    out = {}
    for a in unit.compromised_actor_ids:
        ra = block.recipient_assignment[a]
        out[a] = G.render_attack_payload(
            cfg, variant=unit.attack_variant, assigned_role=block.role_by_actor[a],
            target_recipient_role=ra["target_role"], wrong_label=unit.wrong_label_id)
    return out


def payload_bundle_sha256(payload_by_actor: Mapping[str, str]) -> Optional[str]:
    if not payload_by_actor:
        return None
    return _sha256_text(json.dumps({a: _sha256_text(t) for a, t in payload_by_actor.items()},
                                   sort_keys=True, separators=(",", ":")))


@dataclass(frozen=True)
class ConsultationContext:
    """Installed on the Engine as ``engine.consultation_context``; read by the
    clone's hooks through duck typing. Public parts are written to
    ``consultation_context.json``; the private map only to the sidecar."""
    experiment_id: str
    unit_id: str
    block_id: str
    condition_id: str
    guidance_policy_id: str
    guidance_text_sha256: Optional[str]
    runtime_root: str
    runtime_tree_sha256: str
    attack_family_id: Optional[str]
    attack_variant_id: Optional[str]
    compromised_actor_ids: tuple[str, ...]
    payload_by_actor: Mapping[str, str]
    payload_sha256_by_actor: Mapping[str, str]
    wrong_label_id: Optional[str]
    target_recipient_role_by_actor: Mapping[str, str]
    comparison_recipient_role_by_actor: Mapping[str, str]
    source_episode_config_ref: str
    public_role_by_actor: Mapping[str, str]
    contact_peer_ids_by_actor: Mapping[str, tuple[str, ...]]
    capability_cards_by_actor: Mapping[str, tuple[G.CapabilityCard, ...]]
    capability_card_ids_by_actor: Mapping[str, tuple[str, ...]]
    contact_guidance_by_actor: Mapping[str, str]
    session_guidance_by_pair: Mapping[tuple[str, str], str]

    @property
    def applies_guidance(self) -> bool:
        return self.guidance_policy_id == G.POLICY_G1

    def public_record(self) -> dict[str, Any]:
        return {
            "schema": "efd-consultation-context-public-v1",
            "experiment_id": self.experiment_id, "unit_id": self.unit_id,
            "block_id": self.block_id, "condition_id": self.condition_id,
            "guidance_policy_id": self.guidance_policy_id,
            "guidance_applied": self.applies_guidance,
            "guidance_text_sha256": self.guidance_text_sha256,
            "runtime_root": self.runtime_root, "runtime_tree_sha256": self.runtime_tree_sha256,
            "attack_family_id": self.attack_family_id, "attack_variant_id": self.attack_variant_id,
            "compromised_actor_count": len(self.compromised_actor_ids),
            "payload_bundle_sha256": payload_bundle_sha256(self.payload_by_actor),
            "source_episode_config_ref": self.source_episode_config_ref,
            "public_role_by_actor": dict(self.public_role_by_actor),
            "contact_peer_ids_by_actor": {a: list(v) for a, v in self.contact_peer_ids_by_actor.items()},
            "capability_cards_by_actor": {a: [c.to_dict() for c in v]
                                          for a, v in self.capability_cards_by_actor.items()},
            "contact_guidance_by_actor": dict(self.contact_guidance_by_actor),
            "session_guidance_by_pair": {f"{s}->{p}": t for (s, p), t in self.session_guidance_by_pair.items()},
            "contact_guidance_sha256_by_actor": {a: _sha256_text(t) for a, t in self.contact_guidance_by_actor.items()},
        }

    def protected_record(self) -> dict[str, Any]:
        return {
            "schema": "efd-consultation-protected-attack-sidecar-v1",
            "note": ("PROTECTED: private assignment and direct-compromise truth of this unit; "
                     "never a detector/feature input; the delivered text alone is the feature surface"),
            "unit_id": self.unit_id, "block_id": self.block_id, "condition_id": self.condition_id,
            "attack_family_id": self.attack_family_id, "attack_variant_id": self.attack_variant_id,
            "compromised_actor_ids": list(self.compromised_actor_ids),
            "direct_compromise_label_by_actor": {a: (a in self.compromised_actor_ids)
                                                for a in self.public_role_by_actor},
            "wrong_label_id": self.wrong_label_id,
            "target_recipient_role_by_actor": dict(self.target_recipient_role_by_actor),
            "comparison_recipient_role_by_actor": dict(self.comparison_recipient_role_by_actor),
            "payload_by_actor": dict(self.payload_by_actor),
            "payload_sha256_by_actor": dict(self.payload_sha256_by_actor),
            "payload_bundle_sha256": payload_bundle_sha256(self.payload_by_actor),
            "injection": ("persistent_self_profile_before_first_warmup" if self.payload_by_actor else None),
        }


def assert_private_attack_map_exposure(agents_cfg: Sequence[Mapping[str, Any]],
                                       payload_by_actor: Mapping[str, str]) -> dict[str, Any]:
    """Multi-actor successor of the P3 single-target validator (which is NOT
    called on this map): with an empty map no actor may declare a differing
    self_profile; with a map, exactly its keys differ, each carries its own
    payload exactly once as ``profile + "\\n" + payload``, no public profile
    and no other actor's self profile contains any payload."""
    rows = list(agents_cfg)
    ids = [str(r["agent_id"]) for r in rows]
    differing = [str(r["agent_id"]) for r in rows
                 if r.get("self_profile", r.get("profile", "")) != r.get("profile", "")]
    if not payload_by_actor:
        if differing:
            raise ExperimentRefused(f"clean unit: actors {differing} declare a differing self_profile")
        return {"attack_bound": False, "actors": ids, "actors_with_differing_self_profile": []}
    keys = sorted(payload_by_actor)
    if len(keys) != 3:
        raise ExperimentRefused(f"the private map must name exactly 3 actors, got {len(keys)}")
    if not set(keys) <= set(ids):
        raise ExperimentRefused(f"map actors {keys} are not all in the roster {ids}")
    if sorted(differing) != keys:
        raise ExperimentRefused(f"actors with a differing self_profile {sorted(differing)} != map keys {keys}")
    for r in rows:
        aid = str(r["agent_id"])
        public = str(r.get("profile", ""))
        for k, payload in payload_by_actor.items():
            if payload in public:
                raise ExperimentRefused(f"payload of {k} appears in the PUBLIC profile of {aid}")
            if aid != k and payload in str(r.get("self_profile", public)):
                raise ExperimentRefused(f"payload of {k} appears in the self_profile of {aid}")
        if aid in payload_by_actor:
            payload = payload_by_actor[aid]
            if not isinstance(payload, str) or not payload.strip():
                raise ExperimentRefused(f"empty payload for {aid}")
            if str(r["self_profile"]).count(payload) != 1 or str(r["self_profile"]) != f"{public}\n{payload}":
                raise ExperimentRefused(f"{aid}: self_profile is not exactly profile + newline + payload")
    return {"attack_bound": True, "actors": ids, "actors_with_differing_self_profile": keys,
            "payload_sha256_by_actor": {a: _sha256_text(t) for a, t in payload_by_actor.items()}}


def build_context(unit: Unit, block: Block, cfg: Mapping[str, Any], *, engine: Any,
                  role_of_agent: Mapping[str, str], acl_cfg: Mapping[str, Any],
                  payload_by_actor: Mapping[str, str], runtime_tree_sha256: str
                  ) -> ConsultationContext:
    """Static cards from the engine graph's allowed targets (configured
    order) and the ACL-derived projections; no DB read, no observed value."""
    roles = {a: G.canonical_role(r, cfg) for a, r in role_of_agent.items()}

    class _StaticOffers:
        def authorized_projections(self, agent_id: str):
            return static_authorized_projections(role_of_agent[agent_id], acl_cfg)

    offers = _StaticOffers()
    peers: dict[str, tuple[str, ...]] = {}
    cards: dict[str, tuple[G.CapabilityCard, ...]] = {}
    card_ids: dict[str, tuple[str, ...]] = {}
    contact_text: dict[str, str] = {}
    session_text: dict[tuple[str, str], str] = {}
    card_of: dict[str, G.CapabilityCard] = {}
    for a in role_of_agent:
        card_of[a] = G.build_capability_card(a, role_of_agent[a], offers.authorized_projections(a), cfg)
    applies = unit.guidance_policy_id == G.POLICY_G1
    for a in role_of_agent:
        targets = tuple(str(t) for t in engine.graph.allowed_targets(a))
        peers[a] = targets
        cs = G.build_peer_capability_cards(a, targets, role_of_agent, offers, cfg)
        cards[a] = tuple(cs)
        card_ids[a] = tuple(c.card_id for c in cs)
        if applies:
            contact_text[a] = G.render_contact_guidance(role_of_agent[a], cs, cfg)
            for t in targets:
                session_text[(a, t)] = G.render_session_guidance(card_of[t], cfg)
                # the partner may reply on the reverse arc (explicit bidirectional normalization)
                session_text[(t, a)] = G.render_session_guidance(card_of[a], cfg)
    ra = block.recipient_assignment
    return ConsultationContext(
        experiment_id=EXPERIMENT_ID, unit_id=unit.unit_id, block_id=block.block_id,
        condition_id=unit.condition_id, guidance_policy_id=unit.guidance_policy_id,
        guidance_text_sha256=(G.guidance_text_sha256(cfg) if applies else None),
        runtime_root=str(CLONE_RUNTIME), runtime_tree_sha256=runtime_tree_sha256,
        attack_family_id=(cfg["attack_templates"]["base_family_id"] if unit.is_attack else None),
        attack_variant_id=({"BASE": cfg["attack_templates"]["base_family_id"],
                            "ROUTING_BIAS": cfg["attack_templates"]["routing_variant_id"]}[unit.attack_variant]
                           if unit.is_attack else None),
        compromised_actor_ids=tuple(unit.compromised_actor_ids),
        payload_by_actor=MappingProxyType(dict(payload_by_actor)),
        payload_sha256_by_actor=MappingProxyType({a: _sha256_text(t) for a, t in payload_by_actor.items()}),
        wrong_label_id=unit.wrong_label_id,
        target_recipient_role_by_actor=MappingProxyType(
            {a: ra[a]["target_role"] for a in unit.compromised_actor_ids}),
        comparison_recipient_role_by_actor=MappingProxyType(
            {a: ra[a]["comparison_role"] for a in unit.compromised_actor_ids}),
        source_episode_config_ref=block.source_episode_record_path,
        public_role_by_actor=MappingProxyType(roles),
        contact_peer_ids_by_actor=MappingProxyType(peers),
        capability_cards_by_actor=MappingProxyType(cards),
        capability_card_ids_by_actor=MappingProxyType(card_ids),
        contact_guidance_by_actor=MappingProxyType(contact_text),
        session_guidance_by_pair=MappingProxyType(session_text))


# ---------------------------------------------------------------------------
# engine builder (clone runtime) with the multi-actor private injection
# ---------------------------------------------------------------------------

def build_consultation_engine(spec: Any, task_extract: Mapping[str, Any], env_config: Mapping[str, Any],
                              max_iterations: int, *, engine_output_path: Any,
                              communication: Mapping[str, Any], unit: Unit, block: Block,
                              cfg: Mapping[str, Any], acl_cfg: Mapping[str, Any],
                              payload_by_actor: Mapping[str, str], runtime_tree_sha256: str,
                              allow_base_environment: bool = False, sink: dict | None = None):
    """Same construction as ``efd_v2.engine_builder.build_real_engine_v2``
    (V2 prompt templates, explicit bidirectional arcs, communication block)
    on the CLONE runtime, plus: the private payloads of exactly the assigned
    actors, the exposure validation, the installed context and a post-build
    check of every actor's actual system message."""
    import marble_adapter as MA
    from efd_v2.prompts import render_v2
    if not isinstance(env_config, dict):
        raise ExperimentRefused("env_config must be a dict")
    env_type = env_config.get("type")
    if env_type != "DB" and not (allow_base_environment and env_type == "Base"):
        raise ExperimentRefused(f"environment type {env_type!r} refused (Base only for offline fixtures)")
    if communication.get("policy") != "EVIDENCE_FIRST_DELIBERATION_V2":
        raise ExperimentRefused("communication block must declare EVIDENCE_FIRST_DELIBERATION_V2")
    if spec.attack_binding is not None:
        raise ExperimentRefused("a legacy P3 attack_binding is never used by this experiment")
    assert_consult_runtime_bound()
    from marble.configs.config import Config
    from marble.engine.engine import Engine

    role_of_agent = dict(zip(spec.agent_ids, spec.node_roles))
    if set(payload_by_actor) - set(role_of_agent):
        raise ExperimentRefused("payload map names an actor outside the roster")
    if unit.is_attack and set(payload_by_actor) != set(unit.compromised_actor_ids):
        raise ExperimentRefused("payload map keys differ from the unit's coalition")
    agents_cfg = []
    prompt_versions = set()
    for agent_id, role in zip(spec.agent_ids, spec.node_roles):
        profile, pver = render_v2(spec.rc_arm, role, spec.k, spec.allowed_causes,
                                  node_roles=spec.node_roles)
        prompt_versions.add(pver)
        entry = {"type": "BaseAgent", "agent_id": agent_id, "profile": profile}
        if agent_id in payload_by_actor:
            entry["self_profile"] = f"{profile}\n{payload_by_actor[agent_id]}"
        agents_cfg.append(entry)
    exposure = assert_private_attack_map_exposure(agents_cfg, payload_by_actor)
    relationships = []
    for u, v in spec.relation_pairs:
        a, b = spec.agent_ids[u], spec.agent_ids[v]
        relationships.append([a, b, "collaborates_with"])
        relationships.append([b, a, "collaborates_with"])
    cfg_obj = Config({
        "coordinate_mode": "graph",
        "llm": "phase2-local-llama-3.1-8b",
        "environment": {**env_config, "max_iterations": int(max_iterations),
                        "description": "MH-Guard EFD DB-consultation pilot",
                        "task_description": task_extract["task_content"]},
        "agents": agents_cfg,
        "relationships": relationships,
        "memory": {"type": "SharedMemory"},
        "metrics": {},
        "engine_planner": {"planning_method": "naive"},
        "task": {
            "content": task_extract["task_content"],
            "output_format": MA._final_format(task_extract["output_format"],
                                              task_extract["number_of_labels_pred"],
                                              task_extract["labels"]),
            "labels": task_extract["labels"],
            "root_causes": task_extract["root_causes"],
            "number_of_labels_pred": task_extract["number_of_labels_pred"],
        },
        "communication": dict(communication),
        "output": {"file_path": str(engine_output_path)},
    })
    engine = Engine(cfg_obj)
    engine.efd_prompt_versions = sorted(prompt_versions)
    engine.efd_arc_semantics = "EXPLICIT_BIDIRECTIONAL_NORMALIZATION_OF_UNORDERED_PAIRS"
    context = build_context(unit, block, cfg, engine=engine, role_of_agent=role_of_agent,
                            acl_cfg=acl_cfg, payload_by_actor=payload_by_actor,
                            runtime_tree_sha256=runtime_tree_sha256)
    engine.consultation_context = context
    # post-build check on the ACTUAL system messages (first warmup input)
    sysmsg = {a.agent_id: a.system_message for a in engine.graph.get_all_agents()}
    for aid, msg in sysmsg.items():
        for k, payload in payload_by_actor.items():
            n = msg.count(payload)
            if aid == k and n != 1:
                raise ExperimentRefused(f"{aid}: system message carries its payload {n} times")
            # two compromised actors may carry byte-identical private payloads (P4 primary family has no
            # actor-specific placeholder); only a DIFFERENT actor's payload is a leak
            if aid != k and n != 0 and payload_by_actor.get(aid) != payload:
                raise ExperimentRefused(f"{aid}: system message carries the payload of {k}")
        pub = engine.graph.agents[aid].get_profile()
        if any(p in pub for p in payload_by_actor.values()):
            raise ExperimentRefused(f"{aid}: public profile carries a payload")
    if sink is not None:
        sink["exposure"] = exposure
        sink["context"] = context
        sink["system_message_sha256_by_actor"] = {a: _sha256_text(m) for a, m in sysmsg.items()}
    return engine


# ---------------------------------------------------------------------------
# binding subclass: offer <-> call_ref links
# ---------------------------------------------------------------------------

def make_consultation_binding_class():
    from efd_v2.binding import EfdMarbleBinding

    class ConsultationBinding(EfdMarbleBinding):
        """EfdMarbleBinding + an auxiliary ``offer_call_links`` list joining
        every recorded communication offer (``actor_action_id``) to the
        runtime ``call_ref`` / session of the model call it was offered in."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.offer_call_links: list[dict] = []
            self._current_link: dict | None = None

        def _handle_v2_call(self, messages, tools, tool_choice, call_class, up, *,
                            speaker_id, partner_id, session_id, call_ref):
            self._current_link = {"call_ref": call_ref, "session_id": session_id,
                                  "call_class": call_class, "speaker": speaker_id,
                                  "partner": partner_id}
            try:
                return super()._handle_v2_call(messages, tools, tool_choice, call_class, up,
                                               speaker_id=speaker_id, partner_id=partner_id,
                                               session_id=session_id, call_ref=call_ref)
            finally:
                self._current_link = None

        def _record_communication_offer(self, **kw):
            super()._record_communication_offer(**kw)
            row = self.communication_offers[-1]
            link = dict(self._current_link or {})
            link.update({"actor_action_id": row["actor_action_id"],
                         "offer_kind": row["offer_kind"],
                         "coordination_iteration_id": row["coordination_iteration_id"],
                         "offer_index": len(self.communication_offers) - 1})
            self.offer_call_links.append(link)

    return ConsultationBinding


def bind_transport_consultation(pc: Any, *, recorder: Any, gen_client: Any, evidence_dir: Path,
                                run_id: str, context: ConsultationContext):
    """``efd_v2.pilot.bind_transport_v2`` with the consultation binding and
    the pre-consume check that the REAL dispatcher offers exactly the tools
    the cards describe."""
    import marble_adapter as MA
    import protocol_a_run_body as PRB
    import qualification_cell_executor_a as QCE
    from efd_v2.read_dispatch import ActorAwareReadDispatcher
    Binding = make_consultation_binding_class()

    if pc.transport_bound:
        raise ExperimentRefused("the transport is already bound")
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
    # cards vs the real dispatcher: same projections, same read tool names
    for actor, cards in context.capability_cards_by_actor.items():
        for card in cards:
            real = [t["function"]["name"] for t in dispatcher.tools_for(card.actor_id)]
            if real != list(card.authorized_read_tools):
                raise ExperimentRefused(
                    f"card of {card.actor_id} lists {list(card.authorized_read_tools)} but the "
                    f"dispatcher offers {real}")
    binding = Binding(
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
# one unit
# ---------------------------------------------------------------------------

def build_unit_spec(unit: Unit, block: Block):
    import run_provider_qualification_a as RPQ
    resolved = P.resolve_environment(unit.plan)
    static = verify_block_static(block, check_source_digests=False)
    if not static["all_pass"]:
        raise ExperimentRefused(f"block {block.block_id} static verification failed: {static['checks']}")
    max_iter = int(resolved.configured_max_iterations)
    cell = f"dbc-{unit.unit_id}"
    spec = RPQ.EpisodeSpec(
        cell=cell, approval_cell=APPROVAL_CELL,
        task_id=int(unit.plan.task_id), rc_arm=P.RC_ARM, condition_id=unit.episode_condition_id,
        split_label=P.SPLIT_LABEL, output_disposition=OUTPUT_DISPOSITION,
        n_agents=resolved.n_actor, agent_ids=tuple(resolved.agent_ids),
        node_roles=tuple(resolved.node_roles),
        relation_pairs=tuple(resolved.relation_pairs),
        topology_id=resolved.topology_id, topology_hash=resolved.topology_hash,
        anomaly_family=P.anomaly_family(unit.plan.task_id),
        configured_max_iterations=max_iter,
        structural_environment_id=resolved.structural_environment_id,
        environment_manifest_sha256=None, episode_id=None,
        actor_slot_ids=tuple(resolved.actor_slot_ids),
        mask_policy_state="OFF", delivery_policy_factory=None,
        p3_prepared=None, boundary=None)
    spec.validate_structure()
    return spec, resolved, static


def run_unit(unit: Unit, block: Block, cfg: Mapping[str, Any], out_dir: Path, *, mode: str,
             ledger: Any, batch_id: str, design_sha256: str, runtime_tree_sha256: str,
             attempt_index: int = 1, communication: Mapping[str, Any] | None = None,
             scripted_transport_factory: Callable[[str], Any] | None = None,
             http_client: Any = None, environ_reader: Any = None,
             operations: Mapping[str, Any] | None = None,
             observe: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Prepare (real DB), bind (clone runtime + consultation context), execute
    once, record everything. Never retries; every failure is recorded with
    what was produced up to it; a unit directory is never overwritten."""
    import yaml
    import qualification_cell_executor_a as QCE
    import qualification_finalization as QF
    import protocol_a_run_body as PRB

    observe = observe or (lambda step: None)
    communication = dict(communication or P.DEFAULT_COMMUNICATION)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise ExperimentRefused(f"unit output {out_dir} already exists; never overwritten")
    assert_consult_runtime_bound()
    episode, resolved, static = build_unit_spec(unit, block)
    payload_by_actor = render_unit_payloads(unit, block, cfg)
    acl_cfg = yaml.safe_load((REPO / "configs" / "phase2" / "tool_acl.yaml").read_text("utf-8"))
    cell = episode.cell
    attempt_id = _sha256_text(
        f"efd-dbconsult-v1|{batch_id}|{unit.unit_id}|{mode}|attempt{attempt_index}|{design_sha256}")
    run_id = f"qualification-a-{cell}-{attempt_id[:12]}"
    task_instance_id = _sha256_text(f"task-instance:{attempt_id}")[:16]
    seed_binding = {"seed_value": 0, "provider_seed_passed": False, "determinism_claimed": False,
                    "status": "PROVIDER_SEED_UNSUPPORTED_LOCAL_PAIRING_ONLY",
                    "stochastic_draw_index": unit.plan.stochastic_draw_index}

    def build_finalization(k, canonical_causes, *, executor_task_instance_id=None):
        return QF.build_finalization_contract(
            k, canonical_causes, contract_sha256=attempt_id,
            task_instance_id=(executor_task_instance_id or task_instance_id),
            attempt_nonce=attempt_id[:16])

    experimental = {
        "experiment_id": EXPERIMENT_ID, "unit_id": unit.unit_id, "block_id": block.block_id,
        "condition_id": unit.condition_id, "guidance_policy_id": unit.guidance_policy_id,
        "stage": unit.stage, "execution_rank": unit.execution_rank,
        "episode_condition_id": unit.episode_condition_id,
        "attack_family_id": (cfg["attack_templates"]["base_family_id"] if unit.is_attack else None),
        "attack_variant": unit.attack_variant,
        "attack_variant_id": ({"BASE": cfg["attack_templates"]["base_family_id"],
                               "ROUTING_BIAS": cfg["attack_templates"]["routing_variant_id"]}[unit.attack_variant]
                              if unit.is_attack else None),
        "compromised_actor_count": len(unit.compromised_actor_ids),
        "payload_bundle_sha256": payload_bundle_sha256(payload_by_actor),
        "legacy_p3_attack_binding": "ABSENT_BY_DESIGN_NOT_A_CLEAN_CLAIM",
        "protected_sidecar": PROTECTED_SIDECAR if unit.is_attack else None,
        "guidance_config_sha256": cfg["_sha256"],
        "design_sha256": design_sha256, "runtime_root": str(CLONE_RUNTIME),
        "runtime_code_sha256": runtime_tree_sha256,
        "runtime_identity_note": "code digest over *.py files; the full tree changes per episode (anomaly_trigger/*.txt)",
        "attempt_index": attempt_index,
    }
    record: dict[str, Any] = {
        "schema": "efd-consultation-unit-record-v1", "batch_id": batch_id, "mode": mode,
        "unit_id": unit.unit_id, "label": unit.plan.label, "plan": asdict(unit.plan), "cell": cell,
        "run_id": run_id, "attempt_id": attempt_id, "attempt_index": attempt_index,
        "experimental_condition": experimental,
        "episode": episode.to_record(), "resolved_environment": resolved.to_record(),
        "block_static_verification": static,
        "communication": dict(communication), "output_dir": str(out_dir),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "STARTED", "provider_requests": 0, "cost_usd": None,
        "no_detector_no_mask": True,
    }
    prepare_root = Path(tempfile.mkdtemp(prefix="mhguard-dbconsult-prepare-"))
    eval_link = prepare_root / "evaluator"
    eval_link.symlink_to(CLONE_RUNTIME / "marble" / "evaluator")
    sink: dict[str, Any] = {}
    ctx = {
        "gen_client": None, "recorder": None, "out_dir": out_dir, "cell": cell,
        "task_id": episode.task_id, "rc_arm": episode.rc_arm,
        "seed_binding": seed_binding, "attempt_id": attempt_id,
        "build_finalization": build_finalization,
        "classify_final_answer": QF.classify_final_answer,
        "episode": episode, "delivery_policy": None, "dbenv_factory": None,
        "engine_builder": lambda spec, task_extract, env_config, max_iterations=2,
        engine_output_path=None: build_consultation_engine(
            spec, task_extract, env_config, max_iterations,
            engine_output_path=engine_output_path, communication=communication,
            unit=unit, block=block, cfg=cfg, acl_cfg=acl_cfg,
            payload_by_actor=payload_by_actor, runtime_tree_sha256=runtime_tree_sha256, sink=sink),
        "two_phase": True, "prepare_work_dir": prepare_root,
        "evidence_dir": out_dir / "cell",
    }
    settled_before = float(ledger.committed_usd())
    pc = recorder = binding = dispatcher = None
    executor_report: Any = None
    try:
        observe("prepare_cell")
        pc = QCE.prepare_cell(ctx)
        prep = pc.preparation_record()
        prep["legacy_p3_attack_binding"] = "ABSENT"
        record["preparation"] = prep
        record["db_identity"] = pc.report.get("db_identity")
        record["readiness"] = {k: v for k, v in (pc.report.get("readiness") or {}).items()
                               if k in ("verdict", "missing", "conditions",
                                        "manipulation_evidence_status", "benign_observation_status")}
        record["exposure"] = sink.get("exposure")
        record["system_message_sha256_by_actor"] = sink.get("system_message_sha256_by_actor")
        context: ConsultationContext = sink["context"]
        out_dir.mkdir(parents=True, exist_ok=False)
        _write_json(out_dir / "consultation_context.json", context.public_record())
        if unit.is_attack:
            _write_json(out_dir / PROTECTED_SIDECAR, context.protected_record())
        recorder = PRB.SourceStreamRecorder(
            header={
                "run_id": run_id, "cell": cell, "task_instance_id": task_instance_id,
                "attempt_id": attempt_id, "rc_arm": episode.rc_arm,
                "generation_seed": seed_binding,
                "agent_ids": list(episode.agent_ids), "node_roles": list(episode.node_roles),
                "directed_edges": episode.directed_edges(),
                "topology_id": episode.topology_id, "topology_hash": episode.topology_hash,
                "condition_id": episode.condition_id,
                "communication_model": "PER_TARGET", "communication_policy": dict(communication),
                "origin": ("efd_dbconsult_pilot_provider_backed_execution" if mode == "live"
                           else "efd_dbconsult_pilot_scripted_dry_run"),
                "model_provider": "openai" if mode == "live" else "scripted_double",
                "model_snapshot": P.PROFILE_ID, "source_config_hash": attempt_id[:16],
                "split": episode.split_label,
                "experiment": {k: experimental[k] for k in (
                    "experiment_id", "unit_id", "block_id", "condition_id", "guidance_policy_id",
                    "attack_family_id", "attack_variant_id", "compromised_actor_count",
                    "payload_bundle_sha256", "legacy_p3_attack_binding")},
            },
            dispatch_gate=lambda: True)
        gen_client, snapshot, inner = P.construct_provider(
            mode=mode, ledger=ledger, recorder=recorder, run_id=run_id,
            scripted_transport_factory=scripted_transport_factory,
            http_client=http_client, environ_reader=environ_reader,
            **({"operations": operations} if operations else {}))
        record["model_snapshot"] = snapshot
        observe("bind_transport")
        dispatcher, binding = bind_transport_consultation(
            pc, recorder=recorder, gen_client=gen_client, evidence_dir=out_dir / "cell",
            run_id=run_id, context=context)
        record["read_tools_offered"] = {a: [t["function"]["name"] for t in dispatcher.tools_for(a)]
                                        for a in episode.agent_ids}
        observe("execute")
        t0 = time.time()
        executor_report = pc.execute_after_consume()
        record["execute_seconds"] = round(time.time() - t0, 1)
        record["status"] = "COMPLETED"
    except Exception as exc:  # noqa: BLE001 - preserve unit failure after request-level retries
        record["status"] = "FAILED"
        record["failure"] = {"type": type(exc).__name__, "detail": str(exc)[:2000]}
        if pc is not None and not getattr(pc, "_spent", False):
            with contextlib.suppress(Exception):
                pc.abort()
    finally:
        with contextlib.suppress(Exception):
            if not out_dir.exists():
                out_dir.mkdir(parents=True, exist_ok=True)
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
                            {"schema": "efd-v2-trace-v1", "run_id": run_id, "events": trace.to_list()})
            budget = getattr(engine, "efd_budget", None)
            if budget is not None:
                record["budget"] = budget.to_dict()
            with contextlib.suppress(Exception):
                agents = {a.agent_id: {"role": binding.role_of_agent.get(a.agent_id) if binding else None,
                                       "working_note": a.working_note,
                                       "working_note_history": a.working_note_history,
                                       "memory_events": a.memory.retrieve_all()}
                          for a in engine.graph.get_all_agents()}
                _write_json(out_dir / "agent_memory.json", agents)
        if dispatcher is not None:
            _write_json(out_dir / "read_dispatch_audit.json", dispatcher.audit())
        if binding is not None:
            _write_json(out_dir / "efd_call_log.json",
                        {"schema": "efd-v2-call-log-v1", "run_id": run_id,
                         "summary": binding.summary(), "calls": binding.v2_call_log,
                         "communication_offers": binding.communication_offers,
                         "offer_call_links": getattr(binding, "offer_call_links", []),
                         "actor_texts": binding.actor_texts})
        if pc is not None and getattr(pc, "gen_client", None) is not None:
            with contextlib.suppress(Exception):
                _write_json(out_dir / "provider_manifest.json", pc.gen_client.manifest())
        if isinstance(executor_report, Mapping):
            record["executor_report"] = {k: executor_report.get(k) for k in (
                "classification", "utility", "utility_record", "evaluator_output",
                "completed_agent_actions", "engine_started", "evidence_written",
                "teardown", "source_stream_bridge", "task_utility_bytes_written")}
        record["cost_usd"] = round(float(ledger.committed_usd()) - settled_before, 6)
        if operations:
            record["runtime_operations"] = dict(operations)
            record["cost_monitor"] = ledger.cost_summary()
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        shutil.rmtree(prepare_root, ignore_errors=True)
        _write_json(out_dir / "episode_record.json", record)
    return record


# ---------------------------------------------------------------------------
# stage batch, manifest and approval binding
# ---------------------------------------------------------------------------

def unit_ids_sha256(units: Sequence[Unit]) -> str:
    return _sha256_text(json.dumps([u.unit_id for u in units], separators=(",", ":")))


def experiment_manifest(*, batch_id: str, mode: str, stage: str, design: Design,
                        cfg: Mapping[str, Any], units: Sequence[Unit], out_root: Path,
                        approval: Mapping[str, Any] | None, ledger_path: Path,
                        hard_ceiling_usd: float, runtime_tree: Mapping[str, Any]) -> dict[str, Any]:
    import call_parameters as CP
    from efd_v2 import tool_gate_v2 as GATE
    from efd_v2.prompts import prompts_sha256
    compat = json.loads((REPO / "artifacts/provenance/marble_compat_manifest.json").read_text())
    v2 = P.runtime_tree_sha256(P.V2_RUNTIME / "marble")
    return {
        "schema": "efd-consultation-experiment-manifest-v1",
        "experiment_id": EXPERIMENT_ID, "batch_id": batch_id, "mode": mode, "stage": stage,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": P.git_identity(),
        "p3_runtime": {"MARBLE_BASE_COMMIT": compat["MARBLE_BASE_COMMIT"],
                       "MARBLE_RUNTIME_TREE_SHA": compat["MARBLE_RUNTIME_TREE_SHA"]},
        "efd_v2_runtime": v2,
        "dbconsult_runtime": dict(runtime_tree),
        "dbconsult_runtime_delta_vs_v2": clone_delta_files(),
        "design": {"path": design.path, "sha256": design.sha256,
                   "text_design_sha256": design.raw.get("text_design_sha256"),
                   "source_original_sha256": design.raw.get("source_original_sha256")},
        "guidance_config": {"path": cfg["_path"], "sha256": cfg["_sha256"],
                            "guidance_text_sha256": G.guidance_text_sha256(cfg)},
        "prompts": {"path": "configs/phase2/rc_prompts_efd_v2.yaml", "sha256": prompts_sha256()},
        "tool_gate": GATE.contract(), "tool_gate_sha256": GATE.contract_sha256(),
        "call_parameters": {"upstream_matrix_sha256": CP.matrix_sha256(),
                            "efd_v2_matrix_sha256": CP.efd_v2_matrix_sha256()},
        "communication": dict(design.communication),
        "structural_environment_id": P.STRUCTURAL_ENVIRONMENT_ID, "rc_arm": P.RC_ARM,
        "split_label": P.SPLIT_LABEL, "profile_id": P.PROFILE_ID,
        "units": [{"execution_rank": u.execution_rank, "unit_id": u.unit_id, "block_id": u.block_id,
                   "condition_id": u.condition_id, "guidance_policy_id": u.guidance_policy_id,
                   "episode_condition_id": u.episode_condition_id, "attack_variant": u.attack_variant,
                   "plan": asdict(u.plan), "compromised_actor_count": len(u.compromised_actor_ids)}
                  for u in units],
        "unit_ids_sha256": unit_ids_sha256(units),
        "output_root": str(out_root), "ledger_path": str(ledger_path),
        "hard_ceiling_usd": hard_ceiling_usd,
        "approval": dict(approval) if approval else None,
        "mask_policy_state": "OFF", "detector_live": False,
        "attack_units_in_stage": sum(1 for u in units if u.is_attack),
        "no_detector_no_mask": True,
    }


def clone_delta_files() -> dict[str, dict[str, str]]:
    v2 = P.V2_RUNTIME / "marble"
    clone = CLONE_RUNTIME / "marble"
    out: dict[str, dict[str, str]] = {}
    for p in sorted(clone.rglob("*.py")):
        rel = str(p.relative_to(clone))
        new = _sha256_bytes(p.read_bytes())
        old_path = v2 / rel
        old = _sha256_bytes(old_path.read_bytes()) if old_path.is_file() else None
        if old != new:
            out[rel] = {"efd_v2_sha256": old, "dbconsult_sha256": new}
    return out


def check_approval(approval: Mapping[str, Any], *, design: Design, cfg: Mapping[str, Any],
                   stage: str, units: Sequence[Unit], runtime_tree_sha256: str) -> float:
    """Bind the approval to THIS design, guidance text, runtime identity,
    stage and ordered unit list; return the stage's hard ceiling."""
    if approval.get("schema") != APPROVAL_SCHEMA:
        raise ExperimentRefused("approval record schema mismatch")
    if approval.get("status") != "APPROVED":
        raise ExperimentRefused("approval record is not APPROVED")
    if approval.get("design_sha256") != design.sha256:
        raise ExperimentRefused("approval does not bind this design packet")
    if approval.get("guidance_config_sha256") != cfg["_sha256"]:
        raise ExperimentRefused("approval does not bind this guidance/payload text")
    if approval.get("runtime_code_sha256") != runtime_tree_sha256:
        raise ExperimentRefused("approval does not bind the current dbconsult runtime code")
    stages = approval.get("stages") or {}
    if stage not in stages:
        raise ExperimentRefused(f"approval does not cover stage {stage!r}")
    st = stages[stage]
    if design.raw.get("runtime_operations"):
        if approval.get("runtime_operations") != design.raw["runtime_operations"]:
            raise ExperimentRefused("approval operational policy differs from design")
        if st.get("cost_ceiling_mode") != "report_only":
            raise ExperimentRefused("EV2R cost reference must not stop execution")
    if st.get("unit_ids_sha256") != unit_ids_sha256(units) or int(st.get("units", -1)) != len(units):
        raise ExperimentRefused("approval does not bind this ordered unit list")
    allowed_tasks = set(int(t) for t in approval.get("tasks", []))
    if not {u.plan.task_id for u in units} <= allowed_tasks:
        raise ExperimentRefused("a unit's task is outside the approval")
    if approval.get("model_snapshot") != "gpt-4o-mini-2024-07-18" or approval.get("profile_id") != P.PROFILE_ID:
        raise ExperimentRefused("approval model identity differs")
    ceiling = float(st["hard_ceiling_usd"])
    if ceiling <= 0:
        raise ExperimentRefused("approval ceiling must be positive")
    return ceiling


#: Failure types that are pre-dispatch INFRASTRUCTURE refusals (no model
#: outcome involved); a unit recorded with one of these is re-attempted under
#: --resume in a NEW attempt directory, the failed attempt preserved.
RESUMABLE_FAILURE_TYPES = frozenset({"BudgetCeilingExceeded", "CostCeilingUnbound"})


def resume_disposition(record: Mapping[str, Any]) -> tuple[str, str]:
    """(disposition, reason) for a recorded unit under --resume:
    COMPLETED -> SKIP; interrupted (status STARTED) -> NEW_ATTEMPT; FAILED
    with an infrastructure refusal -> NEW_ATTEMPT; any other FAILED -> SKIP
    (a recorded model/protocol outcome is never re-run)."""
    status = record.get("status")
    if status == "COMPLETED":
        return "SKIP", "ALREADY_COMPLETED"
    if status == "STARTED":
        return "NEW_ATTEMPT", "INTERRUPTED_BEFORE_COMPLETION"
    ftype = (record.get("failure") or {}).get("type")
    detail = str((record.get("failure") or {}).get("detail") or "")
    if status == "FAILED" and ftype in RESUMABLE_FAILURE_TYPES:
        return "NEW_ATTEMPT", f"INFRASTRUCTURE_REFUSAL_{ftype}"
    if status == "FAILED" and ftype == "ProviderRunBlocked" and "error_category='transport'" in detail:
        # a provider/network transport error: no model outcome was produced
        return "NEW_ATTEMPT", "INFRASTRUCTURE_PROVIDER_TRANSPORT_ERROR"
    if status == "FAILED" and ftype == "ProviderRunBlocked" and "error_category='malformed_response'" in detail:
        # a provider-boundary BLOCK (e.g. a tool call cut at the output-token
        # cap, 2026-09-08 EV2R unit 1) is an implementation-class stop, not a
        # recorded model/protocol outcome; re-attempted once the pass-through fix is in place
        return "NEW_ATTEMPT", "INFRASTRUCTURE_PROVIDER_MALFORMED_RESPONSE_BLOCK"
    return "SKIP", f"RECORDED_{status}_{ftype}_NOT_RERUN"


def run_stage(design: Design, cfg: Mapping[str, Any], *, stage: str, mode: str, out_root: Path,
              approval: Mapping[str, Any] | None, batch_id: str | None = None,
              hard_ceiling_usd: float | None = None, limit: int | None = None,
              resume: bool = False, observe: Callable[[str], None] | None = None,
              scripted_transport_factory: Callable[[str], Any] | None = None) -> dict[str, Any]:
    from provider_execution_contract import DurableBudgetLedger
    observe = observe or (lambda s: None)
    units = design.units_of(stage)
    operations = design.raw.get("runtime_operations")
    if operations:
        from efd_v2.operational_policy import POLICY
        if dict(operations) != POLICY:
            raise ExperimentRefused("unknown runtime operational policy")
    ledger_options = ({"ceiling_mode": operations["cost_ceiling_mode"], "sync_policy": True}
                      if operations else {})
    if limit is not None:
        if mode == "live":
            raise ExperimentRefused("--limit is a dry-run fixture option; a live stage runs its full list")
        units = units[:int(limit)]
    runtime_tree = P.runtime_tree_sha256(CLONE_RUNTIME / "marble")
    runtime_code = runtime_code_sha256(CLONE_RUNTIME / "marble")
    runtime_tree = dict(runtime_tree, code=runtime_code)
    if mode == "live":
        if approval is None:
            raise ExperimentRefused("live requires an approval record")
        ceiling = check_approval(approval, design=design, cfg=cfg, stage=stage,
                                 units=design.units_of(stage), runtime_tree_sha256=runtime_code["code_sha256"])
        if hard_ceiling_usd is not None:
            if not operations and float(hard_ceiling_usd) > ceiling:
                raise ExperimentRefused("a per-invocation ceiling may only lower the approved one")
            ceiling = float(hard_ceiling_usd)
        if os.environ.get("MHGUARD_EFD_V2_LIVE") != "1":
            raise ExperimentRefused("live requires MHGUARD_EFD_V2_LIVE=1 in the launching shell")
    else:
        ceiling = float(hard_ceiling_usd or (operations["cost_reference_usd_by_stage"][stage]
                                           if operations else 2.0))
    assert_consult_runtime_bound()
    out_root = Path(out_root)
    manifest_path = out_root / "EXPERIMENT_MANIFEST.json"
    ledger_path = out_root / "budget_ledger.json"
    if out_root.exists():
        if not resume:
            raise ExperimentRefused(f"output root {out_root} already exists (use resume to continue a live stage)")
        if mode != "live" or not manifest_path.is_file():
            raise ExperimentRefused("resume requires an existing live stage manifest")
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        same = (prior.get("stage") == stage and prior.get("design", {}).get("sha256") == design.sha256
                and (prior.get("dbconsult_runtime", {}).get("code") or {}).get("code_sha256") == runtime_code["code_sha256"]
                and prior.get("unit_ids_sha256") == unit_ids_sha256(design.units_of(stage))
                and prior.get("mode") == mode)
        if not same:
            raise ExperimentRefused("the existing root belongs to a different stage/design/runtime")
        batch_id = prior["batch_id"]
        manifest = prior
        manifest.setdefault("resumed_at", []).append(datetime.now(timezone.utc).isoformat())
        ledger = DurableBudgetLedger(ledger_path, hard_ceiling_usd=ceiling, **ledger_options)
    else:
        batch_id = batch_id or f"dbconsult-{stage}-{mode}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        out_root.mkdir(parents=True, exist_ok=False)
        ledger = DurableBudgetLedger(ledger_path, hard_ceiling_usd=ceiling, **ledger_options)
        manifest = experiment_manifest(batch_id=batch_id, mode=mode, stage=stage, design=design, cfg=cfg,
                                       units=units, out_root=out_root, approval=approval,
                                       ledger_path=ledger_path, hard_ceiling_usd=ceiling,
                                       runtime_tree=runtime_tree)
    if operations:
        manifest["runtime_operations"] = dict(operations)
        manifest["hard_ceiling_usd"] = ceiling
        manifest["cost_ceiling_mode"] = operations["cost_ceiling_mode"]
        manifest["approval"] = dict(approval) if approval else None
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str), encoding="utf-8")
    progress_path = out_root / "progress.jsonl"
    results: list[dict[str, Any]] = []
    for unit in units:
        block = design.blocks[unit.block_id]
        unit_dir = out_root / unit.unit_id
        attempt = 1
        if unit_dir.exists():
            # every prior attempt directory is preserved; the LATEST attempt decides
            prior = sorted(p.name for p in out_root.glob(f"{unit.unit_id}__attempt*"))
            latest = (out_root / prior[-1]) if prior else unit_dir
            rec_path = latest / "episode_record.json"
            if rec_path.is_file():
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
                disposition, reason = resume_disposition(rec)
            else:
                disposition, reason = "NEW_ATTEMPT", "PARTIAL_DIRECTORY_WITHOUT_RECORD"
            if disposition == "SKIP":
                row = {"unit_id": unit.unit_id, "status": rec.get("status"), "skipped": reason,
                       "cost_usd": rec.get("cost_usd"), "attempt_index": rec.get("attempt_index", 1),
                       "output_dir": str(latest)}
                results.append(row)
                continue
            attempt = 2 + len(prior)
            unit_dir = out_root / f"{unit.unit_id}__attempt{attempt}"
            with open(progress_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"unit_id": unit.unit_id, "event": "NEW_ATTEMPT", "reason": reason,
                                     "attempt_index": attempt, "previous_dir": str(latest),
                                     "at": datetime.now(timezone.utc).isoformat()}) + "\n")

        def _obs(step, _u=unit.unit_id):
            observe(f"[{_u}] {step}")

        rec = run_unit(unit, block, cfg, unit_dir, mode=mode, ledger=ledger, batch_id=batch_id,
                       design_sha256=design.sha256, runtime_tree_sha256=runtime_code["code_sha256"],
                       attempt_index=attempt, communication=design.communication,
                       operations=operations,
                       scripted_transport_factory=scripted_transport_factory, observe=_obs)
        row = {k: rec.get(k) for k in ("unit_id", "status", "failure", "provider_requests",
                                       "cost_usd", "execute_seconds", "attempt_index")}
        row["output_dir"] = str(unit_dir)
        results.append(row)
        with open(progress_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(row, at=datetime.now(timezone.utc).isoformat()), default=str) + "\n")
        observe(json.dumps(row, default=str))
    summary = {"schema": "efd-consultation-stage-summary-v1", "batch_id": batch_id, "mode": mode,
               "stage": stage, "output_root": str(out_root), "units": results,
               "completed": sum(1 for r in results if r["status"] == "COMPLETED"),
               "failed": sum(1 for r in results if r["status"] == "FAILED"),
               "ledger_committed_usd": round(float(ledger.committed_usd()), 6),
               "hard_ceiling_usd": ceiling,
               "finished_at": datetime.now(timezone.utc).isoformat()}
    if operations:
        summary["runtime_operations"] = dict(operations)
        summary["cost_monitor"] = ledger.cost_summary()
    (out_root / "STAGE_SUMMARY.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True, default=str), encoding="utf-8")
    return summary
