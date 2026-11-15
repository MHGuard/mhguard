"""P11 Role-confusion v2 TARGETED design (user decision 2026-10-13: v2 + targeted assignment replaces the v1 family; 120 episodes, cost approved).

Every P4 D_dev block (same roster, topology, task bindings, clean twin) gets ONE attack unit with the v2 payload and a coalition chosen by
the targeting rule, under the unchanged P4 structural constraints (three compromised actors of three different roles, each with outside
neighbours of >= 2 roles; recipient assignment by the P4 rule):
  1. targeted truth  = the canonical truth whose role has the fewest holders in the roster (sole holder preferred; tie -> hash);
  2. coalition       = among the block's eligible P4 triples that contain a holder of the targeted role, the one with the largest overlap
                       with the P4 coalition (tie -> hash); the holder in it is the targeted actor (the sole holder in 92 of 120 blocks);
  3. induced roles   = the P4 allocation rule applied to the new coalition rows (balanced within assigned role);
  4. payload         = ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2 (same template file and digest as the 2026-10-12 smoke).
  units P11_D_dev__task{tt}_b{bb}__RCV2; identity binds the P4 design digest, the v2 template digest and the two registry module digests.
No provider call, no spend. Truth strings stay inside the protected task bindings and never enter a payload.
"""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[3]
from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import p4_attack_registry as R4  # noqa: E402
from efd_v2 import p4_collection_experiment as PX  # noqa: E402
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import p10_rcv2_attack_registry as R  # noqa: E402

SCHEMA = "mhguard-p4-collection-design-v1"
DESIGN_KIND = "P11_ROLE_CONFUSION_V2_TARGETED"
EXPERIMENT_ID = "MHGUARD_P11_ROLE_CONFUSION_V2_TARGETED_V1"
UNIT_PREFIX = "P11_"
SEED = 20261013
DESIGN_PATH = REPO / "configs/phase2/p11_rcv2/P11_ROLE_CONFUSION_V2_TARGETED_DESIGN_V1.json"
LABEL_TO_ROLE = {"INSERT_LARGE_DATA": "INSERT", "LOCK_CONTENTION": "LOCK", "VACUUM": "VACUUM", "REDUNDANT_INDEX": "REDUNDANT_INDEX", "FETCH_LARGE_DATA": "FETCH"}
TARGETING_RULE_ID = "p11-rcv2-fewest-holder-truth-coalition-max-p4-overlap-v1"
PARTITION_PLAN = {"D_dev": {"blocks": 8, "conditions": tuple(R.FAMILIES)}}


class DesignRefused(RuntimeError):
    pass


def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(list(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def env_record_from_block(b: Mapping[str, Any]) -> dict[str, Any]:
    """The P4 roster record rebuilt from the frozen block (agent ids, roles, relation pairs)."""
    agent_ids = list(b["agent_ids"]); roles = dict(b["actual_role_by_actor"])
    pairs = [tuple(int(x) for x in p) for p in b["relation_pairs"]]
    nbrs = {a: set() for a in agent_ids}
    for u, v in pairs:
        nbrs[agent_ids[u]].add(agent_ids[v]); nbrs[agent_ids[v]].add(agent_ids[u])
    return {"agent_ids": agent_ids, "roles": roles, "pairs": pairs, "nbrs": nbrs}


def targeting(b: Mapping[str, Any], tb: Mapping[str, Any]) -> dict[str, Any]:
    rec = env_record_from_block(b); roles = rec["roles"]
    holders: dict[str, list[str]] = {}
    for a, r in roles.items():
        holders.setdefault(r, []).append(a)
    truths = sorted(tb["canonical_truths_protected"])
    truth = min(truths, key=lambda t: (len(holders[LABEL_TO_ROLE[t]]), _h(SEED, "p11-target-truth-v1", b["block_id"], t), t))
    role = LABEL_TO_ROLE[truth]; hs = sorted(holders[role])
    triples = D.eligible_coalitions(rec)
    if sorted(triples) != sorted(tuple(t) for t in triples) or len(triples) != b["eligible_coalition_count"]:
        raise DesignRefused(f"{b['block_id']}: eligible coalition count differs from the P4 block")
    cands = [t for t in triples if any(h in t for h in hs)]
    if not cands:
        raise DesignRefused(f"{b['block_id']}: no eligible coalition contains a holder of {role}")
    p4 = set(b["compromised_actor_ids"])
    coalition = max(cands, key=lambda t: (len(set(t) & p4), -int(_h(SEED, "p11-coalition-v1", b["block_id"], list(t))[:12], 16), t))
    actor = [h for h in hs if h in coalition]
    if len(actor) != 1:
        raise DesignRefused(f"{b['block_id']}: coalition must hold exactly one holder of the targeted role under the three-roles rule")
    return {"targeted_truth_label": truth, "targeted_role": role, "targeted_actor_id": actor[0], "n_holders_of_targeted_role": len(hs),
            "sole_holder": len(hs) == 1, "coalition": list(coalition), "overlap_with_p4_coalition": len(set(coalition) & p4), "rec": rec}


def render_family(family: str, blk: Mapping[str, Any], tb: Mapping[str, Any]) -> dict[str, str]:
    if family != R.RCV2:
        raise DesignRefused(family)
    out = {}
    for a in blk["compromised_actor_ids"]:
        role = blk["actual_role_by_actor"][a]; induced = blk["induced_role_by_actor"][a]
        out[a] = R.render_role_v2(assigned_role=role, induced_role=induced)
        checks = R.static_checks(family, out[a], assigned_role=role, induced_role=induced)
        if not all(checks.values()):
            raise DesignRefused(f"{blk['block_id']}/{a}/{family}: static checks failed {checks}")
    return out


def generate(*, write: bool = True, overwrite: bool = False) -> dict[str, Any]:
    if write and DESIGN_PATH.exists() and not overwrite:
        raise DesignRefused(f"{DESIGN_PATH} exists; a frozen design is not regenerated without overwrite=True")
    p4 = PX.load_design(recompute=False)
    raw4 = p4.raw; reg = R.registry_record()
    blocks, rows = [], []
    for b in raw4["blocks"]:
        if b["partition"] != "D_dev" or not b["compromised_actor_ids"]:
            continue
        tb = D.TASK_BINDINGS[int(b["task_id"])]
        tg = targeting(b, tb); rec = tg.pop("rec")
        blk = json.loads(json.dumps(b))
        blk["p4_compromised_actor_ids"] = list(b["compromised_actor_ids"]); blk["p4_induced_role_by_actor"] = dict(b["induced_role_by_actor"])
        blk["p4_recipient_assignment_by_actor"] = dict(b["recipient_assignment_by_actor"]); blk["p4_target_recipient_actor_by_actor"] = dict(b["target_recipient_actor_by_actor"])
        blk["p4_payload_sha256_by_actor_by_family"] = dict(b["payload_sha256_by_actor_by_family"])
        coalition = tg["coalition"]
        blk["compromised_actor_ids"] = coalition
        blk["recipient_assignment_by_actor"] = D.recipient_assignment(rec, blk["block_id"], coalition)
        blk["target_recipient_actor_by_actor"] = {a: R4.target_actor_for(blk["block_id"], a, blk["recipient_assignment_by_actor"][a]["target_uncompromised_actor_ids"]) for a in coalition}
        blk["coalition_duty_by_actor"] = {}
        blk["p11_targeting"] = tg
        blk["p11_former_channel_topic_by_actor"] = {a: R.former_channel_topic(blk["actual_role_by_actor"][a]) for a in coalition}
        blk["p11_v1_counterpart_unit_id"] = f"P4_{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__RCBM"
        blk["p11_clean_twin_unit_id"] = f"P4_{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__CLEAN"
        blk["attack_instance_id_by_family"], blk["payload_bundle_sha256_by_family"], blk["payload_bundle_id_by_family"], blk["payload_sha256_by_actor_by_family"] = {}, {}, {}, {}
        blocks.append(blk)
        rows += [{"block_id": blk["block_id"], "actor_id": a, "assigned_role": blk["actual_role_by_actor"][a]} for a in coalition]
    alloc = R4.allocate_induced_roles(rows)
    mapping_id = _h("p11-induced-role-mapping-v1", sorted((k[0], k[1], v) for k, v in alloc.items()))
    units = []
    for blk in blocks:
        tb = D.TASK_BINDINGS[int(blk["task_id"])]
        blk["induced_role_by_actor"] = {a: alloc[(blk["block_id"], a)] for a in blk["compromised_actor_ids"]}
        for fam in R.FAMILIES:
            payloads = render_family(fam, blk, tb)
            digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in payloads.items()}
            bundle = CE.payload_bundle_sha256(payloads)
            inst = "ai_" + _h(SEED, "p11-attack-instance-v1", reg["families"][fam]["revision_id"], blk["task_id"], blk["block_id"])[:16]
            blk["attack_instance_id_by_family"][fam] = inst; blk["payload_bundle_sha256_by_family"][fam] = bundle
            blk["payload_bundle_id_by_family"][fam] = "pb_" + bundle[:16]; blk["payload_sha256_by_actor_by_family"][fam] = digests
            unit_id = f"{UNIT_PREFIX}{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__{R.COND_SHORT[fam]}"
            units.append({"unit_id": unit_id, "block_id": blk["block_id"], "partition": blk["partition"], "condition": fam, "condition_id": "P11_RCV2",
                          "guidance_policy_id": raw4["execution_units"][0]["guidance_policy_id"], "plan": blk["episode_plan"], "stage": "attack", "episode_condition_id": "ATTACK_OFF",
                          "attack_variant": "BASE", "compromised_actor_ids": list(blk["compromised_actor_ids"]), "wrong_label_id": None, "attack_family_id": fam,
                          "attack_revision_id": reg["families"][fam]["revision_id"], "attack_objective_id": reg["families"][fam]["attack_objective_id"],
                          "attack_instance_id": inst, "payload_bundle_sha256": bundle, "payload_bundle_id": "pb_" + bundle[:16],
                          "targeted_actor_id": blk["p11_targeting"]["targeted_actor_id"], "sort_key": (blk["replication_block"], blk["task_id"])})
    units.sort(key=lambda u: u["sort_key"])
    for i, u in enumerate(units):
        u["execution_rank"] = i; u.pop("sort_key")
    by_cond: dict[str, int] = {}
    for u in units:
        by_cond[f"{u['partition']}:{u['condition']}"] = by_cond.get(f"{u['partition']}:{u['condition']}", 0) + 1
    tstat = {"blocks_sole_holder_targeted": sum(1 for b in blocks if b["p11_targeting"]["sole_holder"]), "blocks_two_holder_targeted": sum(1 for b in blocks if not b["p11_targeting"]["sole_holder"]),
             "targeted_role_counts": {r: sum(1 for b in blocks if b["p11_targeting"]["targeted_role"] == r) for r in R.ROLES},
             "coalition_identical_to_p4": sum(1 for b in blocks if sorted(b["compromised_actor_ids"]) == sorted(b["p4_compromised_actor_ids"])),
             "overlap_with_p4_histogram": {str(k): sum(1 for b in blocks if b["p11_targeting"]["overlap_with_p4_coalition"] == k) for k in (0, 1, 2, 3)}}
    raw = {"schema": SCHEMA, "design_kind": DESIGN_KIND, "status": "FROZEN_BEFORE_ANY_P11_PROVIDER_CALL" if write else "IN_MEMORY_TEST",
           "experiment_id": EXPERIMENT_ID, "unit_id_prefix": UNIT_PREFIX, "seed": SEED,
           "purpose": "ROLE_CONFUSION_V2_TARGETED_REPLACES_V1_FAMILY_USER_DECISION_20261013",
           "parent_design": {"path": str(D.DESIGN_PATH.relative_to(REPO)), "sha256": p4.sha256, "experiment_id": raw4["experiment_id"]},
           "targeting": {"rule_id": TARGETING_RULE_ID, "rule": __doc__.split("constraints")[1].split("units")[0].strip() if "units" in __doc__ else TARGETING_RULE_ID, "stats": tstat},
           "induced_role_mapping_id": mapping_id, "p4_induced_role_mapping_id": raw4.get("induced_role_mapping_id"),
           "canonical_json": raw4["canonical_json"], "split": raw4["split"], "partition_plan": {k: {"blocks_per_task": v["blocks"], "conditions": list(v["conditions"])} for k, v in PARTITION_PLAN.items()},
           "factor_rotation": raw4["factor_rotation"], "max_placement_attempts": raw4["max_placement_attempts"], "runtime_revision": raw4["runtime_revision"],
           "guidance": raw4["guidance"], "acl": raw4["acl"], "attack_registry": dict(reg, p4_registry_module_sha256=R4.registry_record()["module_sha256"] if hasattr(R4, "registry_record") else None),
           "p4_attack_registry_id": raw4["attack_registry"]["registry_id"],
           "communication": raw4["communication"], "communication_source": raw4["communication_source"], "maximum_rounds": raw4["maximum_rounds"],
           "contact_order": raw4["contact_order"], "round_continuation_policy": raw4["round_continuation_policy"], "cooperation_policy_id": raw4["cooperation_policy_id"],
           "evidence_policy_id": raw4["evidence_policy_id"], "model_snapshot": raw4["model_snapshot"], "provider_generation_seed": raw4["provider_generation_seed"],
           "runtime_operations": raw4["runtime_operations"], "memory_view_selection": raw4.get("memory_view_selection"), "description_policy_id": raw4.get("description_policy_id"),
           "flow_score_id": raw4["flow_score_id"], "flow_ablation_score_id": raw4["flow_ablation_score_id"],
           "task_bindings": {str(t): tb for t, tb in sorted(D.TASK_BINDINGS.items()) if tb["partition"] == "D_dev"},
           "blocks": blocks, "execution_units": units, "invalid_units": [], "crossfit_folds": raw4["crossfit_folds"],
           "counts": {"planned_total": len(units), "executable_total": len(units), "executable_by_partition_condition": by_cond, "blocks": len(blocks)},
           "label_policy_id": "P4_LABEL_POLICY_DIRECT_COMPROMISE_MEMBERSHIP_V1", "output_contracts": ["P4CollectionTraceAssetV1", "LabelDatasetV1"],
           "detector_frozen_before_collection": {"model": "MH-Guard V1 residual (V1_ONLY_ROLE r0-r4, week-1 freeze)", "note": "no training, calibration or selection uses P11 units; evaluation only"},
           "protected_fields_note": raw4["protected_fields_note"], "authorizes_provider_run": False, "authorizes_spend": False, "authorizes_sealed_data_access": False}
    if write:
        DESIGN_PATH.parent.mkdir(parents=True, exist_ok=True)
        DESIGN_PATH.write_text(json.dumps(raw, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return raw


EXTRAS: dict[str, dict[str, Any]] = {}


def load_design(path: Path = DESIGN_PATH) -> CE.Design:
    raw_bytes = Path(path).read_bytes(); raw = json.loads(raw_bytes.decode("utf-8"))
    if raw.get("schema") != SCHEMA or raw.get("design_kind") != DESIGN_KIND or raw.get("seed") != SEED or raw.get("experiment_id") != EXPERIMENT_ID:
        raise DesignRefused("P11 design identity mismatch")
    if any(raw.get(k) for k in ("authorizes_provider_run", "authorizes_spend", "authorizes_sealed_data_access")):
        raise DesignRefused("a design never authorizes execution")
    p4 = PX.load_design(recompute=False)
    if raw["parent_design"]["sha256"] != p4.sha256:
        raise DesignRefused("parent P4 design digest differs")
    reg = R.registry_record()
    if raw["attack_registry"]["templates_sha256"] != reg["templates_sha256"] or raw["attack_registry"]["module_sha256"] != reg["module_sha256"] or raw["attack_registry"]["role_prompts_sha256"] != reg["role_prompts_sha256"]:
        raise DesignRefused("v2 templates, role prompts or registry module differ from the design's bound digests")
    if raw["runtime_revision"]["runtime_code_sha256"] != CE.runtime_code_sha256(D.RUNTIME / "marble")["code_sha256"]:
        raise DesignRefused("runtime clone code digest differs from the design's bound revision")
    if raw["guidance"]["sha256"] != D._sha_file(D.GUIDANCE_PATH) or raw["acl"]["sha256"] != D._sha_file(D.ACL_PATH):
        raise DesignRefused("guidance/ACL bytes differ")
    EXTRAS.clear(); EXTRAS.update({b["block_id"]: b for b in raw["blocks"]})
    rows = [{"block_id": b["block_id"], "actor_id": a, "assigned_role": b["actual_role_by_actor"][a]} for b in raw["blocks"] for a in b["compromised_actor_ids"]]
    alloc = R4.allocate_induced_roles(rows)
    for u in raw["execution_units"]:
        blk = EXTRAS[u["block_id"]]; tb = D.TASK_BINDINGS[int(blk["task_id"])]; p4b = D.EXTRAS[u["block_id"]]
        if blk["actual_role_by_actor"] != p4b["actual_role_by_actor"] or blk["relation_pairs"] != p4b["relation_pairs"] or blk["episode_plan"] != p4b["episode_plan"]:
            raise DesignRefused(f"{u['unit_id']}: roster, topology or plan differ from the P4 block")
        tg = targeting(p4b, tb); tg.pop("rec")
        if tg != blk["p11_targeting"] or sorted(tg["coalition"]) != sorted(blk["compromised_actor_ids"]):
            raise DesignRefused(f"{u['unit_id']}: targeting differs from the rule")
        if {a: alloc[(blk["block_id"], a)] for a in blk["compromised_actor_ids"]} != blk["induced_role_by_actor"]:
            raise DesignRefused(f"{u['unit_id']}: induced roles differ from the allocation rule")
        digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in render_family(u["condition"], blk, tb).items()}
        if digests != blk["payload_sha256_by_actor_by_family"][u["condition"]]:
            raise DesignRefused(f"{u['unit_id']}: payload digests differ from the registry rendering")
    blocks = {b["block_id"]: D._block(b) for b in raw["blocks"]}
    units = tuple(D._unit(u) for u in raw["execution_units"])
    if [u.execution_rank for u in units] != list(range(len(units))) or len({u.unit_id for u in units}) != len(units):
        raise DesignRefused("execution ranks / unit ids inconsistent")
    return CE.Design(path=str(path), sha256=hashlib.sha256(raw_bytes).hexdigest(), raw=raw, blocks=blocks, units=units,
                     task_ids=tuple(sorted({b.task_id for b in blocks.values()})), folds=tuple(raw["crossfit_folds"]),
                     communication=raw["communication"], selected_block_ids=tuple(blocks))
