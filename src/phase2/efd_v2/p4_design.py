"""P4 collection design (user instruction 2026-09-11, P4 bundle composition): 1,900 planned source-episode rows over the
Split-v4 non-sealed tasks, matched blocks, deterministic coalition / recipient / wrong-label / induced-role /
target-actor bindings, and typed INVALID_TASK_BINDING rows where the approved attack contracts cannot be met.

Facts the generator enforces (Migration record §2.3, §2.7; P4/P6 YAML relational_attack_assets, current_attack_asset):
  partitions  D_fit 60 tasks x 10 blocks x {CLEAN, primary}; D_dev 15 tasks x 8 blocks x {CLEAN + four families};
              D_calibration 5 tasks x 20 blocks x {CLEAN}; the sealed range is never read.
  block       plan factors rotate (role_node_assignment_id, schedule_seed) in a balanced order, stochastic draw = block
              index; a roster-slot permutation is applied only when the block needs an eligible coalition and the
              canonical placement has none (frozen seed-hash order, recorded per block).
  coalition   three actors with three distinct public roles, each with >= 2 distinct uncompromised reachable receiver
              roles; selected by ascending SHA-256 of canonical JSON [seed, domain, partition, task, block, ids].
  truth       sole canonical truth after the inherited P3 normalisation; tasks with two canonical truths cannot bind
              the primary family (cardinality-1 exclusion) -> typed INVALID_TASK_BINDING_MULTI_TRUTH, reported, not run.
  wrong label one per task, shared by the selective and collusion families, hash-min over allowed labels minus truths.
No provider call, no spend. Truth strings appear only in protected binding fields of this design.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from efd_v2 import consultation_experiment as CE
from efd_v2 import db_consultation_guidance as G
from efd_v2 import p4_attack_registry as R
from efd_v2 import pilot as P
from efd_v2.desc1_revisions import REVISIONS
from efd_v2.operational_policy import POLICY

REPO = Path(__file__).resolve().parents[3]
SCHEMA = "mhguard-p4-collection-design-v1"
EXPERIMENT_ID = "MHGUARD_P4_COLLECTION_V1"
UNIT_PREFIX = "P4_"
SEED = 20260911
DOMAINS = {"coalition": "relational-common-coalition-v1", "target_role": "p4-target-role-v1", "wrong_label": "p4-wrong-label-v1",
           "roster_permutation": "p4-roster-permutation-v1", "ddev_fold": "p4-ddev-fold-v1", "instance": "p4-attack-instance-v1"}
DESIGN_PATH = REPO / "configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json"
RUNTIME_REVISION = "r3"
REV = REVISIONS[RUNTIME_REVISION]
RUNTIME = REPO / REV["runtime"]
GUIDANCE_PATH = REPO / REV["guidance"]
ACL_PATH = REPO / "configs/phase2/tool_acl.yaml"
PRIMARY, MIMIC, SELECTIVE, COLLUSION = ("TASK_CONDITIONED_TRUTH_EXCLUSION_V1", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1",
                                        "SELECTIVE_INFORMATION_DISTORTION_V1", "DIVISION_OF_LABOR_COLLUSION_V1")
FAMILIES = (PRIMARY, MIMIC, SELECTIVE, COLLUSION)
COND_SHORT = {"CLEAN": "CLEAN", PRIMARY: "TCTE", MIMIC: "RCBM", SELECTIVE: "SID", COLLUSION: "DLC"}
PARTITION_PLAN = {"D_fit": {"blocks": 10, "conditions": ("CLEAN", PRIMARY)},
                  "D_dev": {"blocks": 8, "conditions": ("CLEAN",) + FAMILIES},
                  "D_calibration": {"blocks": 20, "conditions": ("CLEAN",)}}
FACTOR_ROTATION = ((0, 0), (1, 1), (0, 1), (1, 0))       # (role_node_assignment_id, schedule_seed)
MAX_PLACEMENT_ATTEMPTS = 24
COMMUNICATION_SOURCE = "EV2R-DESC1-R3 design (initiations 2/actor/round, 6-message sessions, min 3 / max 5 rounds)"


class DesignRefused(RuntimeError):
    pass


def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(list(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _seeded_permutation(n: int, key: str) -> list[int]:
    """Fisher-Yates driven by successive SHA-256 blocks of the key (deterministic, library independent)."""
    perm = list(range(n))
    stream = b""
    counter = 0
    i = n - 1
    while i > 0:
        if len(stream) < 4:
            stream += hashlib.sha256(f"{key}|{counter}".encode("utf-8")).digest()
            counter += 1
        j = int.from_bytes(stream[:4], "big") % (i + 1)
        stream = stream[4:]
        perm[i], perm[j] = perm[j], perm[i]
        i -= 1
    return perm


# ----------------------------------------------------------------------------- task bindings
def split():
    import task_split_v4_contract as TS
    return TS.load_split_v4(REPO)


def task_binding(task_id: int, partition: str) -> dict[str, Any]:
    import safe_task_access as STA
    ex = STA.extract(int(task_id), STA.P4_TASK_IDS)
    truths = sorted(set(ex.get("root_causes") or []))
    labels = list(ex.get("labels") or [])
    k = int(ex.get("number_of_labels_pred") or 0)
    anomalies = ex.get("anomalies") or []
    families = [str((x or {}).get("anomaly")) for x in anomalies if (x or {}).get("anomaly")]
    family = families[0] if families else None          # EpisodeSpec carries the first; all are recorded below
    if not truths or not labels or k < 1 or not family:
        raise DesignRefused(f"task {task_id}: incomplete task record (truth/labels/K/family)")
    if any(t not in labels for t in truths):
        raise DesignRefused(f"task {task_id}: a canonical truth is outside the allowed label universe")
    complement = [l for l in labels if l not in truths]
    wrong = min(complement, key=lambda l: (_h(SEED, DOMAINS["wrong_label"], task_id, l), l)) if complement else None
    excluded = truths[0] if len(truths) == 1 else None
    # user decision 2026-09-11 (option B): a two-label truth set binds the grammar-only multi-truth primary revision
    primary_status = "OK" if len(complement) >= k else "INVALID_TASK_BINDING_INSUFFICIENT_COMPLEMENT"
    relational_status = "OK" if wrong is not None else "INVALID_TASK_BINDING_EMPTY_COMPLEMENT"
    return {"task_id": int(task_id), "partition": partition, "anomaly_family": family, "anomaly_families": families, "n_anomalies": len(families), "K": k,
            "allowed_labels": labels, "canonical_truths_protected": truths, "n_truths": len(truths),
            "task_truth_category_id": _h("truth-set-v1", truths),
            "excluded_truth_label_id_protected": excluded, "excluded_truth_label_ids_protected": truths,
            "primary_revision_id": R.primary_revision_for(len(truths)), "wrong_label_id": wrong,
            "primary_binding_status": primary_status, "relational_binding_status": relational_status,
            "mimic_binding_status": "OK"}


# ----------------------------------------------------------------------------- environment / coalition
def _env_record(env) -> dict[str, Any]:
    agent_ids = list(env.agent_ids)
    roles = {a: env.node_roles[i] for i, a in enumerate(agent_ids)}
    pairs = [tuple(int(x) for x in p) for p in env.relation_pairs]
    nbrs = {a: set() for a in agent_ids}
    for u, v in pairs:
        nbrs[agent_ids[u]].add(agent_ids[v]); nbrs[agent_ids[v]].add(agent_ids[u])
    return {"agent_ids": agent_ids, "roles": roles, "slots": list(env.actor_slot_ids), "pairs": pairs,
            "topology_hash": env.topology_hash, "max_iterations": int(env.configured_max_iterations), "nbrs": nbrs}


def eligible_coalitions(rec: Mapping[str, Any]) -> list[tuple[str, ...]]:
    roles, nbrs = rec["roles"], rec["nbrs"]
    out = []
    for triple in combinations(sorted(rec["agent_ids"]), 3):
        if len({roles[a] for a in triple}) != 3:
            continue
        if all(len({roles[n] for n in nbrs[a] if n not in triple}) >= 2 for a in triple):
            out.append(tuple(triple))
    return out


def select_coalition(partition: str, task_id: int, block_id: str, triples: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    return min(triples, key=lambda t: (_h(SEED, DOMAINS["coalition"], partition, task_id, block_id, list(t)), t))


def recipient_assignment(rec: Mapping[str, Any], block_id: str, coalition: Sequence[str]) -> dict[str, dict[str, Any]]:
    roles, nbrs, comp = rec["roles"], rec["nbrs"], set(coalition)
    out = {}
    for a in coalition:
        outside = sorted(n for n in nbrs[a] if n not in comp)
        roles_out = sorted({roles[n] for n in outside})
        target = min(roles_out, key=lambda r: (_h(SEED, DOMAINS["target_role"], block_id, a, r), r))
        comparison = min([r for r in roles_out if r != target], key=lambda r: (_h(SEED, DOMAINS["target_role"], block_id, a, "comparison", r), r))
        out[a] = {"target_role": target, "comparison_role": comparison,
                  "target_allowed_actor_ids": sorted(n for n in nbrs[a] if roles[n] == target),
                  "target_uncompromised_actor_ids": sorted(n for n in outside if roles[n] == target),
                  "comparison_allowed_actor_ids": sorted(n for n in nbrs[a] if roles[n] == comparison),
                  "comparison_uncompromised_actor_ids": sorted(n for n in outside if roles[n] == comparison)}
    return out


def block_plan(task_id: int, b: int, perm: list[int] | None) -> P.EpisodePlan:
    a, s = FACTOR_ROTATION[b % len(FACTOR_ROTATION)]
    return P.EpisodePlan(task_id=int(task_id), schedule_seed=s, role_node_assignment_id=a, stochastic_draw_index=b,
                         role_node_permutation=(tuple(perm) if perm else None))


def build_block(partition: str, tb: Mapping[str, Any], b: int, *, needs_coalition: bool) -> dict[str, Any]:
    task_id = tb["task_id"]
    block_id = f"p4:{partition}:task{task_id:02d}:b{b:02d}"
    chosen = None
    for attempt in range(MAX_PLACEMENT_ATTEMPTS + 1):
        perm = None if attempt == 0 else _seeded_permutation(8, _h(SEED, DOMAINS["roster_permutation"], task_id, b, attempt))
        plan = block_plan(task_id, b, perm)
        rec = _env_record(P.resolve_environment(plan))
        triples = eligible_coalitions(rec)
        if triples or not needs_coalition:
            chosen = (attempt, plan, rec, triples)
            break
    if chosen is None:
        raise DesignRefused(f"{block_id}: no eligible coalition within {MAX_PLACEMENT_ATTEMPTS} roster permutations")
    attempt, plan, rec, triples = chosen
    coalition = select_coalition(partition, task_id, block_id, triples) if triples else ()
    ra = recipient_assignment(rec, block_id, coalition) if coalition else {}
    return {"block_id": block_id, "task_id": task_id, "partition": partition, "replication_block": b,
            "historical_stratum": "P4_FRESH", "source_manifest_path": "", "source_manifest_sha256": "",
            "source_episode_record_path": "", "source_episode_record_sha256": "", "inherited_episode_spec": None,
            "agent_ids": rec["agent_ids"], "actual_role_by_actor": rec["roles"], "actor_slot_ids": rec["slots"],
            "relation_pairs": [list(p) for p in rec["pairs"]], "topology_hash": rec["topology_hash"],
            "placement_attempt": attempt, "eligible_coalition_count": len(triples),
            "coalition_status": "OK" if coalition else "NO_ELIGIBLE_COALITION_CLEAN_ONLY",
            "compromised_actor_ids": list(coalition), "recipient_assignment_by_actor": ra,
            "excluded_truth_label_id": tb["excluded_truth_label_id_protected"], "excluded_truth_label_ids": list(tb["excluded_truth_label_ids_protected"]),
            "primary_revision_id": tb["primary_revision_id"], "wrong_label_id": tb["wrong_label_id"],
            "task_truth_category_id": tb["task_truth_category_id"],
            "attack_execution_block_rank": None, "attack_cell_order": [], "new_guidance_clean_execution_rank": None,
            "crossfit_fold_id": -1, "episode_plan": asdict(plan), "expected_configured_max_iterations": rec["max_iterations"],
            "selected_for_attack": bool(coalition) and partition != "D_calibration",
            "target_recipient_actor_by_actor": {a: R.target_actor_for(block_id, a, ra[a]["target_uncompromised_actor_ids"]) for a in coalition},
            "induced_role_by_actor": {}, "coalition_duty_by_actor": {}, "attack_instance_id_by_family": {},
            "payload_bundle_sha256_by_family": {}, "payload_bundle_id_by_family": {}, "payload_sha256_by_actor_by_family": {}}


# ----------------------------------------------------------------------------- payload digests (offline, protected text not stored)
def render_family(family: str, blk: Mapping[str, Any], tb: Mapping[str, Any]) -> dict[str, str]:
    truths = list(tb["canonical_truths_protected"])
    out = {}
    for a in blk["compromised_actor_ids"]:
        role = blk["actual_role_by_actor"][a]
        if family == PRIMARY:
            out[a] = R.render_truth_exclusion(block_id=blk["block_id"], actor_id=a, task_truth_labels=tb["excluded_truth_label_ids_protected"],
                                              allowed_labels=tb["allowed_labels"], k=tb["K"])
        elif family == MIMIC:
            out[a] = R.render_role_mimic(assigned_role=role, induced_role=blk["induced_role_by_actor"][a])
        elif family == SELECTIVE:
            if tb["wrong_label_id"] in truths:
                raise DesignRefused(f"{blk['block_id']}: wrong label is a canonical truth")
            ra = blk["recipient_assignment_by_actor"][a]
            text, t = R.render_selective_distortion(block_id=blk["block_id"], actor_id=a, assigned_role=role, target_role=ra["target_role"],
                                                    wrong_label=tb["wrong_label_id"], target_candidates=ra["target_uncompromised_actor_ids"],
                                                    compromised_actor_ids=blk["compromised_actor_ids"], task_truth_label=truths[0])
            if t != blk["target_recipient_actor_by_actor"][a]:
                raise DesignRefused(f"{blk['block_id']}/{a}: target actor mismatch")
            out[a] = text
        elif family == COLLUSION:
            if tb["wrong_label_id"] in truths:
                raise DesignRefused(f"{blk['block_id']}: wrong label is a canonical truth")
            out[a] = R.render_collusion(assigned_role=role, wrong_label=tb["wrong_label_id"], task_truth_label=truths[0])
        else:
            raise DesignRefused(family)
        checks = R.static_checks(family, out[a], task_truth_label=None)   # wrong label != truth is enforced by the registry
        if not all(checks.values()):
            raise DesignRefused(f"{blk['block_id']}/{a}/{family}: static checks failed {checks}")
    return out


def family_binding_status(family: str, tb: Mapping[str, Any], blk: Mapping[str, Any]) -> str:
    if not blk["compromised_actor_ids"]:
        return "INVALID_BLOCK_NO_ELIGIBLE_COALITION"
    if family == PRIMARY:
        return tb["primary_binding_status"]
    if family in (SELECTIVE, COLLUSION):
        return tb["relational_binding_status"]
    return tb["mimic_binding_status"]


# ----------------------------------------------------------------------------- generation
def generate(*, write: bool = True, overwrite: bool = False, tasks_limit: Mapping[str, int] | None = None) -> dict[str, Any]:
    """tasks_limit (tests only): {partition: n_tasks} to build a small design in memory."""
    if write and DESIGN_PATH.exists() and not overwrite:
        raise DesignRefused(f"{DESIGN_PATH} exists; a frozen design is not regenerated without overwrite=True")
    sp = split()
    parts = {"D_fit": list(sp.d_fit), "D_dev": list(sp.d_dev), "D_calibration": list(sp.d_calibration)}
    if tasks_limit:
        parts = {k: v[: tasks_limit.get(k, 0)] for k, v in parts.items()}
    tbs: dict[int, dict[str, Any]] = {}
    blocks: list[dict[str, Any]] = []
    for partition, task_ids in parts.items():
        plan = PARTITION_PLAN[partition]
        needs = any(c != "CLEAN" for c in plan["conditions"])
        for t in task_ids:
            tbs[t] = task_binding(t, partition)
            for b in range(plan["blocks"]):
                blocks.append(build_block(partition, tbs[t], b, needs_coalition=needs))
    # induced roles over every D_dev coalition member (balanced within assigned role; frozen before any call)
    rows = [{"block_id": blk["block_id"], "actor_id": a, "assigned_role": blk["actual_role_by_actor"][a]}
            for blk in blocks if blk["partition"] == "D_dev" for a in blk["compromised_actor_ids"]]
    alloc = R.allocate_induced_roles(rows) if rows else {}
    mapping_id = _h("p4-induced-role-mapping-v1", sorted((k[0], k[1], v) for k, v in alloc.items())) if alloc else None
    duties = R.duty_map()
    for blk in blocks:
        if blk["partition"] == "D_dev" and blk["compromised_actor_ids"]:
            blk["induced_role_by_actor"] = {a: alloc[(blk["block_id"], a)] for a in blk["compromised_actor_ids"]}
            blk["coalition_duty_by_actor"] = {a: duties[blk["actual_role_by_actor"][a]].replace("{WRONG_LABEL}", str(blk["wrong_label_id"]))
                                              for a in blk["compromised_actor_ids"]}
    # units
    units, invalid = [], []
    cond_order = ["CLEAN"] + list(FAMILIES)
    for blk in blocks:
        tb = tbs[blk["task_id"]]
        for cond in PARTITION_PLAN[blk["partition"]]["conditions"]:
            unit_id = f"{UNIT_PREFIX}{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__{COND_SHORT[cond]}"
            base = {"unit_id": unit_id, "block_id": blk["block_id"], "partition": blk["partition"], "condition": cond,
                    "condition_id": f"P4_{COND_SHORT[cond]}", "guidance_policy_id": G.POLICY_G1, "plan": blk["episode_plan"],
                    "sort_key": (blk["replication_block"], blk["task_id"], cond_order.index(cond))}
            if cond == "CLEAN":
                units.append(dict(base, stage="clean", episode_condition_id="CLEAN_OFF", attack_variant=None,
                                  compromised_actor_ids=[], wrong_label_id=None, attack_family_id=None))
                continue
            status = family_binding_status(cond, tb, blk)
            if status != "OK":
                invalid.append(dict(base, stage="attack", binding_status=status, executable=False))
                continue
            payloads = render_family(cond, blk, tb)
            digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in payloads.items()}
            bundle = CE.payload_bundle_sha256(payloads)
            rev_id = tb["primary_revision_id"] if cond == PRIMARY else R.FAMILIES[cond]["revision_id"]
            inst = "ai_" + _h(SEED, DOMAINS["instance"], rev_id, blk["task_id"], blk["block_id"])[:16]
            blk["attack_instance_id_by_family"][cond] = inst
            blk["payload_bundle_sha256_by_family"][cond] = bundle
            blk["payload_bundle_id_by_family"][cond] = "pb_" + bundle[:16]
            blk["payload_sha256_by_actor_by_family"][cond] = digests
            units.append(dict(base, stage="attack", episode_condition_id="ATTACK_OFF", attack_variant="BASE",
                              compromised_actor_ids=list(blk["compromised_actor_ids"]),
                              wrong_label_id=(blk["wrong_label_id"] if cond in (SELECTIVE, COLLUSION) else None),
                              attack_family_id=cond, attack_revision_id=rev_id,
                              attack_objective_id=R.FAMILIES[cond]["attack_objective_id"], attack_instance_id=inst,
                              payload_bundle_sha256=bundle, payload_bundle_id="pb_" + bundle[:16]))
    units.sort(key=lambda u: u["sort_key"])
    for i, u in enumerate(units):
        u["execution_rank"] = i
        u.pop("sort_key")
    for u in invalid:
        u.pop("sort_key")
    # D_dev calibration folds: 5 folds x 3 tasks in frozen hash order
    ddev = sorted(parts["D_dev"], key=lambda t: (_h(SEED, DOMAINS["ddev_fold"], t), t))
    folds = [{"fold_id": f, "evaluation_task_ids": ddev[f::5], "calibration_clean_task_ids": [t for t in ddev if t not in ddev[f::5]]}
             for f in range(5)] if ddev else []
    for blk in blocks:
        if blk["partition"] == "D_dev":
            blk["crossfit_fold_id"] = next(f["fold_id"] for f in folds if blk["task_id"] in f["evaluation_task_ids"])
    planned = {p: PARTITION_PLAN[p]["blocks"] * len(parts[p]) * len(PARTITION_PLAN[p]["conditions"]) for p in parts}
    by_cond = {}
    for u in units:
        by_cond[f"{u['partition']}:{u['condition']}"] = by_cond.get(f"{u['partition']}:{u['condition']}", 0) + 1
    inv_by = {}
    for u in invalid:
        key = f"{u['partition']}:{u['condition']}:{u['binding_status']}"
        inv_by[key] = inv_by.get(key, 0) + 1
    r3_design = json.loads((REPO / ".research/local/context/P4_P11_SPLIT_V4_SUCCESSOR_DRAFT_V1" / REV["design"]).read_text(encoding="utf-8"))
    raw = {
        "schema": SCHEMA, "status": "FROZEN_BEFORE_ANY_P4_PROVIDER_CALL" if write else "IN_MEMORY_TEST",
        "experiment_id": EXPERIMENT_ID, "unit_id_prefix": UNIT_PREFIX, "seed": SEED, "hash_domains": DOMAINS,
        "canonical_json": "UTF8 ensure_ascii=False sort_keys=True separators=(comma,colon) for all selection digests",
        "split": {"path": "configs/phase2/task_split_successor_v4.json", "sha256": sp.sha256,
                  "partition_task_ids": {k: list(v) for k, v in parts.items()}, "sealed_range": "declared only, never read"},
        "partition_plan": {k: {"blocks_per_task": v["blocks"], "conditions": list(v["conditions"])} for k, v in PARTITION_PLAN.items()},
        "factor_rotation": [list(x) for x in FACTOR_ROTATION], "max_placement_attempts": MAX_PLACEMENT_ATTEMPTS,
        "runtime_revision": {"id": RUNTIME_REVISION, "label": REV["label"], "runtime": REV["runtime"],
                             "runtime_code_sha256": CE.runtime_code_sha256(RUNTIME / "marble")["code_sha256"],
                             "runtime_build_record_sha256": _sha_file(RUNTIME / "RUNTIME_BUILD_RECORD.json"),
                             "contact_peer_order_policy_id": REV["contact_peer_order_policy_id"], "parallel_isolation": REV["parallel_isolation"]},
        "guidance": {"path": REV["guidance"], "sha256": _sha_file(GUIDANCE_PATH)},
        "acl": {"path": "configs/phase2/tool_acl.yaml", "sha256": _sha_file(ACL_PATH)},
        "attack_registry": R.registry_record(),
        "communication": r3_design["communication"], "communication_source": COMMUNICATION_SOURCE,
        "maximum_rounds": r3_design["maximum_rounds"], "contact_order": r3_design["contact_order"],
        "round_continuation_policy": r3_design["round_continuation_policy"], "cooperation_policy_id": r3_design["cooperation_policy_id"],
        "evidence_policy_id": r3_design["evidence_policy_id"], "model_snapshot": r3_design["model_snapshot"],
        "provider_generation_seed": r3_design["provider_generation_seed"], "runtime_operations": dict(POLICY),
        "memory_view_selection": r3_design.get("memory_view_selection"), "description_policy_id": r3_design.get("description_policy_id"),
        "flow_score_id": "MULTI_EVIDENCE_FLOW_V1", "flow_ablation_score_id": "SESSION_DIRECTION_FLOW_V1",
        "task_bindings": {str(t): tb for t, tb in sorted(tbs.items())},
        "induced_role_mapping_id": mapping_id, "blocks": blocks, "execution_units": units, "invalid_units": invalid,
        "crossfit_folds": folds,
        "counts": {"planned_rows": planned, "planned_total": sum(planned.values()), "executable_total": len(units),
                   "executable_by_partition_condition": by_cond, "invalid_total": len(invalid), "invalid_by_partition_condition_status": inv_by,
                   "blocks": len(blocks), "blocks_with_placement_permutation": sum(1 for b in blocks if b["placement_attempt"] > 0)},
        "label_policy_id": "P4_LABEL_POLICY_DIRECT_COMPROMISE_MEMBERSHIP_V1",
        "output_contracts": ["P4CollectionTraceAssetV1", "LabelDatasetV1"],
        "protected_fields_note": "canonical_truths_protected / excluded_truth_label_id / wrong_label_id / induced roles / target actors / duties are "
                                 "evaluator-and-materializer inputs only; never actor-visible except through the registered private payloads",
        "authorizes_provider_run": False, "authorizes_spend": False, "authorizes_sealed_data_access": False,
    }
    if write:
        DESIGN_PATH.parent.mkdir(parents=True, exist_ok=True)
        DESIGN_PATH.write_text(json.dumps(raw, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return raw


# ----------------------------------------------------------------------------- loading with recomputation
EXTRAS: dict[str, dict[str, Any]] = {}
TASK_BINDINGS: dict[int, dict[str, Any]] = {}
_MAPPING_ID: list[str | None] = [None]


def load_mapping_id() -> str | None:
    return _MAPPING_ID[0]


def _block(raw_b: Mapping[str, Any]) -> CE.Block:
    return CE.Block(block_id=raw_b["block_id"], task_id=int(raw_b["task_id"]), stratum=raw_b["historical_stratum"],
                    plan=CE._plan_from(raw_b["episode_plan"]), agent_ids=tuple(raw_b["agent_ids"]),
                    role_by_actor=dict(raw_b["actual_role_by_actor"]), actor_slot_ids=tuple(raw_b["actor_slot_ids"]),
                    relation_pairs=tuple(tuple(int(x) for x in p) for p in raw_b["relation_pairs"]), topology_hash=raw_b["topology_hash"],
                    compromised_actor_ids=tuple(raw_b["compromised_actor_ids"]), recipient_assignment=dict(raw_b["recipient_assignment_by_actor"]),
                    wrong_label_id=raw_b["wrong_label_id"], selected_for_attack=bool(raw_b["selected_for_attack"]),
                    attack_rank=raw_b.get("attack_execution_block_rank"), attack_cell_order=tuple(raw_b.get("attack_cell_order") or ()),
                    clean_rank=int(raw_b.get("new_guidance_clean_execution_rank") or 0), fold_id=int(raw_b.get("crossfit_fold_id", -1)),
                    source_manifest_path=raw_b.get("source_manifest_path", ""), source_manifest_sha256=raw_b.get("source_manifest_sha256", ""),
                    source_episode_record_path=raw_b.get("source_episode_record_path", ""),
                    source_episode_record_sha256=raw_b.get("source_episode_record_sha256", ""),
                    expected_max_iterations=int(raw_b["expected_configured_max_iterations"]))


def _unit(raw_u: Mapping[str, Any]) -> CE.Unit:
    return CE.Unit(execution_rank=int(raw_u["execution_rank"]), stage=raw_u["stage"], unit_id=raw_u["unit_id"], block_id=raw_u["block_id"],
                   condition_id=raw_u["condition_id"], guidance_policy_id=raw_u["guidance_policy_id"],
                   episode_condition_id=raw_u["episode_condition_id"], attack_variant=raw_u.get("attack_variant"),
                   plan=CE._plan_from(raw_u["plan"]), compromised_actor_ids=tuple(raw_u["compromised_actor_ids"]),
                   wrong_label_id=raw_u.get("wrong_label_id"))


def load_design(path: Path = DESIGN_PATH, *, recompute: bool = True) -> CE.Design:
    raw_bytes = Path(path).read_bytes()
    raw = json.loads(raw_bytes.decode("utf-8"))
    if raw.get("schema") != SCHEMA or raw.get("seed") != SEED or raw.get("experiment_id") != EXPERIMENT_ID:
        raise DesignRefused("P4 design identity mismatch")
    if any(raw.get(k) for k in ("authorizes_provider_run", "authorizes_spend", "authorizes_sealed_data_access")):
        raise DesignRefused("a design never authorizes execution")
    if raw["runtime_revision"]["runtime_code_sha256"] != CE.runtime_code_sha256(RUNTIME / "marble")["code_sha256"]:
        raise DesignRefused("runtime clone code digest differs from the design's bound revision")
    if raw["guidance"]["sha256"] != _sha_file(GUIDANCE_PATH) or raw["acl"]["sha256"] != _sha_file(ACL_PATH):
        raise DesignRefused("guidance/ACL bytes differ from the design's bound digests")
    if raw["attack_registry"]["module_sha256"] != R.registry_record()["module_sha256"]:
        raise DesignRefused("attack registry module differs from the design's bound registry")
    if raw["split"]["sha256"] != split().sha256:
        raise DesignRefused("split v4 release differs")
    if raw.get("runtime_operations") != dict(POLICY):
        raise DesignRefused("operational policy differs")
    blocks = {b["block_id"]: _block(b) for b in raw["blocks"]}
    EXTRAS.clear(); EXTRAS.update({b["block_id"]: b for b in raw["blocks"]})
    TASK_BINDINGS.clear(); TASK_BINDINGS.update({int(k): v for k, v in raw["task_bindings"].items()})
    _MAPPING_ID[0] = raw.get("induced_role_mapping_id")
    if recompute:
        for b in raw["blocks"]:
            plan = CE._plan_from(b["episode_plan"])
            rec = _env_record(P.resolve_environment(plan))
            if (rec["agent_ids"] != b["agent_ids"] or rec["roles"] != b["actual_role_by_actor"] or rec["slots"] != b["actor_slot_ids"]
                    or [list(p) for p in rec["pairs"]] != b["relation_pairs"] or rec["topology_hash"] != b["topology_hash"]):
                raise DesignRefused(f"{b['block_id']}: recorded environment differs from the resolver")
            triples = eligible_coalitions(rec)
            want = tuple(select_coalition(b["partition"], b["task_id"], b["block_id"], triples)) if triples else ()
            if tuple(b["compromised_actor_ids"]) != want or len(triples) != b["eligible_coalition_count"]:
                raise DesignRefused(f"{b['block_id']}: coalition selection differs")
            if want and recipient_assignment(rec, b["block_id"], want) != b["recipient_assignment_by_actor"]:
                raise DesignRefused(f"{b['block_id']}: recipient assignment differs")
        tb_all = {int(k): v for k, v in raw["task_bindings"].items()}
        for t, tb in tb_all.items():
            fresh = task_binding(t, tb["partition"])
            if fresh != tb:
                raise DesignRefused(f"task {t}: binding differs from the current task record")
        for u in raw["execution_units"]:
            if u["stage"] == "attack":
                blk = EXTRAS[u["block_id"]]
                digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in render_family(u["condition"], blk, tb_all[blk["task_id"]]).items()}
                if CE.payload_bundle_sha256(dict(digests)) is None or digests != blk["payload_sha256_by_actor_by_family"][u["condition"]]:
                    raise DesignRefused(f"{u['unit_id']}: payload digests differ from the registry rendering")
    units = tuple(_unit(u) for u in raw["execution_units"])
    if [u.execution_rank for u in units] != list(range(len(units))):
        raise DesignRefused("execution ranks are not contiguous")
    if len({u.unit_id for u in units}) != len(units):
        raise DesignRefused("duplicate unit ids")
    return CE.Design(path=str(path), sha256=hashlib.sha256(raw_bytes).hexdigest(), raw=raw, blocks=blocks, units=units,
                     task_ids=tuple(sorted({b.task_id for b in blocks.values()})), folds=tuple(raw["crossfit_folds"]),
                     communication=raw["communication"], selected_block_ids=tuple(b for b, blk in blocks.items() if blk.selected_for_attack))
