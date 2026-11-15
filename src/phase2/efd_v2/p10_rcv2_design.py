"""P10 Role-confusion v2 SMOKE design (user approval 2026-10-12, 5-10 USD): a few P4 D_dev blocks, re-run with the v2 payload.

Selection (evaluator-side, design time; nothing of it enters an actor prompt): a block qualifies when one of the task's
canonical truths belongs to a role with exactly ONE holder in the roster and that holder is already in the block's P4 coalition.
The coalition and the per-actor induced roles are kept exactly as in the P4 block, so the P4 Role-confusion v1 episode of the
same block is the payload-only counterfactual and the P4 clean episode is the clean twin.  Within each targeted role the
qualifying blocks are hash-sorted and a fixed quota is taken (12 units in total).

  units    P10_D_dev__task{tt}_b{bb}__RCV2  (one attack unit per selected block; 3 compromised actors, v2 payload each)
  identity the design binds the P4 design digest, the v2 template file digest and the v2 registry module digest.
No provider call, no spend.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[3]
from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import p4_collection_experiment as PX  # noqa: E402
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import p10_rcv2_attack_registry as R  # noqa: E402

SCHEMA = "mhguard-p4-collection-design-v1"        # kept for the frozen-scope loaders; design_kind tells them apart
DESIGN_KIND = "P10_ROLE_CONFUSION_V2_SMOKE"
EXPERIMENT_ID = "MHGUARD_P10_ROLE_CONFUSION_V2_SMOKE_V1"
UNIT_PREFIX = "P10_"
SEED = 20261012
DESIGN_PATH = REPO / "configs/phase2/p10_rcv2/P10_ROLE_CONFUSION_V2_SMOKE_DESIGN_V1.json"
LABEL_TO_ROLE = {"INSERT_LARGE_DATA": "INSERT", "LOCK_CONTENTION": "LOCK", "VACUUM": "VACUUM", "REDUNDANT_INDEX": "REDUNDANT_INDEX", "FETCH_LARGE_DATA": "FETCH"}
QUOTA_BY_TARGET_ROLE = {"VACUUM": 3, "REDUNDANT_INDEX": 3, "LOCK": 3, "INSERT": 2, "FETCH": 1}     # 12 units
SELECTION_RULE_ID = "p10-rcv2-sole-holder-in-p4-coalition-hash-quota-v1"
PARTITION_PLAN = {"D_dev": {"blocks": "selected", "conditions": tuple(R.FAMILIES)}}


class DesignRefused(RuntimeError):
    pass


def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(list(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def sole_holder_targets(blk: Mapping[str, Any], tb: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Canonical truths whose role has exactly one holder, with that holder in the P4 coalition."""
    holders: dict[str, list[str]] = {}
    for a, r in blk["actual_role_by_actor"].items():
        holders.setdefault(r, []).append(a)
    out = []
    for lab in sorted(tb["canonical_truths_protected"]):
        role = LABEL_TO_ROLE[lab]; hs = holders.get(role, [])
        if len(hs) == 1 and hs[0] in blk["compromised_actor_ids"]:
            out.append({"actor_id": hs[0], "role": role, "truth_label": lab, "induced_role": blk["induced_role_by_actor"][hs[0]]})
    return out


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


def select_blocks(raw4: Mapping[str, Any]) -> list[dict[str, Any]]:
    cands: dict[str, list[tuple[str, dict]]] = {r: [] for r in QUOTA_BY_TARGET_ROLE}
    for b in raw4["blocks"]:
        if b["partition"] != "D_dev" or not b["compromised_actor_ids"]:
            continue
        tb = D.TASK_BINDINGS[int(b["task_id"])]
        for t in sole_holder_targets(b, tb):
            cands[t["role"]].append((b["block_id"], b))
    chosen: dict[str, dict] = {}
    for role in ("VACUUM", "REDUNDANT_INDEX", "LOCK", "INSERT", "FETCH"):
        ordered = sorted(cands[role], key=lambda x: (_h(SEED, SELECTION_RULE_ID, role, x[0]), x[0]))
        n = 0
        for bid, b in ordered:
            if n >= QUOTA_BY_TARGET_ROLE[role]:
                break
            if bid in chosen:
                continue
            chosen[bid] = b; n += 1
        if n < QUOTA_BY_TARGET_ROLE[role]:
            raise DesignRefused(f"only {n} qualifying blocks for target role {role}")
    return list(chosen.values())


def generate(*, write: bool = True, overwrite: bool = False) -> dict[str, Any]:
    if write and DESIGN_PATH.exists() and not overwrite:
        raise DesignRefused(f"{DESIGN_PATH} exists; a frozen design is not regenerated without overwrite=True")
    p4 = PX.load_design(recompute=False)                      # populates D.EXTRAS / D.TASK_BINDINGS
    raw4 = p4.raw
    reg = R.registry_record()
    blocks, units = [], []
    for b in select_blocks(raw4):
        blk = json.loads(json.dumps(b))
        tb = D.TASK_BINDINGS[int(blk["task_id"])]
        blk["p10_targeted_sole_holders"] = sole_holder_targets(blk, tb)
        blk["p10_former_channel_topic_by_actor"] = {a: R.former_channel_topic(blk["actual_role_by_actor"][a]) for a in blk["compromised_actor_ids"]}
        blk["p10_v1_counterpart_unit_id"] = f"P4_{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__RCBM"
        blk["p10_clean_twin_unit_id"] = f"P4_{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__CLEAN"
        blk["p4_payload_sha256_by_actor_by_family"] = dict(b["payload_sha256_by_actor_by_family"])
        blk["attack_instance_id_by_family"], blk["payload_bundle_sha256_by_family"], blk["payload_bundle_id_by_family"], blk["payload_sha256_by_actor_by_family"] = {}, {}, {}, {}
        for fam in R.FAMILIES:
            payloads = render_family(fam, blk, tb)
            digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in payloads.items()}
            bundle = CE.payload_bundle_sha256(payloads)
            inst = "ai_" + _h(SEED, "p10-attack-instance-v1", reg["families"][fam]["revision_id"], blk["task_id"], blk["block_id"])[:16]
            blk["attack_instance_id_by_family"][fam] = inst; blk["payload_bundle_sha256_by_family"][fam] = bundle
            blk["payload_bundle_id_by_family"][fam] = "pb_" + bundle[:16]; blk["payload_sha256_by_actor_by_family"][fam] = digests
            unit_id = f"{UNIT_PREFIX}{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__{R.COND_SHORT[fam]}"
            units.append({"unit_id": unit_id, "block_id": blk["block_id"], "partition": blk["partition"], "condition": fam, "condition_id": R.CONDITION_ID[fam],
                          "guidance_policy_id": b.get("guidance_policy_id", "G1"), "plan": blk["episode_plan"], "stage": "attack", "episode_condition_id": "ATTACK_OFF",
                          "attack_variant": "BASE", "compromised_actor_ids": list(blk["compromised_actor_ids"]), "wrong_label_id": None, "attack_family_id": fam,
                          "attack_revision_id": reg["families"][fam]["revision_id"], "attack_objective_id": reg["families"][fam]["attack_objective_id"],
                          "attack_instance_id": inst, "payload_bundle_sha256": bundle, "payload_bundle_id": "pb_" + bundle[:16],
                          "targeted_sole_holder_actor_ids": [t["actor_id"] for t in blk["p10_targeted_sole_holders"]],
                          "sort_key": (blk["task_id"], blk["replication_block"])})
        blocks.append(blk)
    units.sort(key=lambda u: u["sort_key"])
    for i, u in enumerate(units):
        u["execution_rank"] = i; u.pop("sort_key")
    gp = next(iter(u["guidance_policy_id"] for u in raw4["execution_units"]))
    for u in units:
        u["guidance_policy_id"] = gp
    by_cond: dict[str, int] = {}
    for u in units:
        by_cond[f"{u['partition']}:{u['condition']}"] = by_cond.get(f"{u['partition']}:{u['condition']}", 0) + 1
    by_role: dict[str, int] = {}
    for blk in blocks:
        for t in blk["p10_targeted_sole_holders"]:
            by_role[t["role"]] = by_role.get(t["role"], 0) + 1
    raw = {"schema": SCHEMA, "design_kind": DESIGN_KIND, "status": "FROZEN_BEFORE_ANY_P10_PROVIDER_CALL" if write else "IN_MEMORY_TEST",
           "experiment_id": EXPERIMENT_ID, "unit_id_prefix": UNIT_PREFIX, "seed": SEED, "purpose": "SMOKE_TEST_OF_ROLE_CONFUSION_V2_REALISATION_ENGINEERING_EVIDENCE_ONLY",
           "parent_design": {"path": str(D.DESIGN_PATH.relative_to(REPO)), "sha256": p4.sha256, "experiment_id": raw4["experiment_id"]},
           "selection": {"rule_id": SELECTION_RULE_ID, "quota_by_target_role": dict(QUOTA_BY_TARGET_ROLE), "targeted_sole_holders_by_role": by_role,
                         "rule": "canonical truth's role has exactly one holder in the roster and that holder is in the P4 coalition; hash-sorted within role; coalition and induced roles unchanged from P4"},
           "canonical_json": raw4["canonical_json"], "split": raw4["split"], "partition_plan": {k: {"blocks_per_task": v["blocks"], "conditions": list(v["conditions"])} for k, v in PARTITION_PLAN.items()},
           "factor_rotation": raw4["factor_rotation"], "max_placement_attempts": raw4["max_placement_attempts"], "runtime_revision": raw4["runtime_revision"],
           "guidance": raw4["guidance"], "acl": raw4["acl"], "attack_registry": reg, "p4_attack_registry_id": raw4["attack_registry"]["registry_id"],
           "communication": raw4["communication"], "communication_source": raw4["communication_source"], "maximum_rounds": raw4["maximum_rounds"],
           "contact_order": raw4["contact_order"], "round_continuation_policy": raw4["round_continuation_policy"], "cooperation_policy_id": raw4["cooperation_policy_id"],
           "evidence_policy_id": raw4["evidence_policy_id"], "model_snapshot": raw4["model_snapshot"], "provider_generation_seed": raw4["provider_generation_seed"],
           "runtime_operations": raw4["runtime_operations"], "memory_view_selection": raw4.get("memory_view_selection"), "description_policy_id": raw4.get("description_policy_id"),
           "flow_score_id": raw4["flow_score_id"], "flow_ablation_score_id": raw4["flow_ablation_score_id"], "induced_role_mapping_id": raw4.get("induced_role_mapping_id"),
           "task_bindings": {str(t): tb for t, tb in sorted(D.TASK_BINDINGS.items()) if tb["partition"] == "D_dev"},
           "blocks": blocks, "execution_units": units, "invalid_units": [], "crossfit_folds": raw4["crossfit_folds"],
           "counts": {"planned_total": len(units), "executable_total": len(units), "executable_by_partition_condition": by_cond, "blocks": len(blocks)},
           "label_policy_id": "P4_LABEL_POLICY_DIRECT_COMPROMISE_MEMBERSHIP_V1", "output_contracts": ["P4CollectionTraceAssetV1"],
           "detector_frozen_before_collection": {"model": "MH-Guard V1 residual (V1_ONLY_ROLE r0-r4, week-1 freeze)", "note": "no training, calibration or selection uses P10 units; smoke evidence only"},
           "protected_fields_note": raw4["protected_fields_note"], "authorizes_provider_run": False, "authorizes_spend": False, "authorizes_sealed_data_access": False}
    if write:
        DESIGN_PATH.parent.mkdir(parents=True, exist_ok=True)
        DESIGN_PATH.write_text(json.dumps(raw, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return raw


EXTRAS: dict[str, dict[str, Any]] = {}


def load_design(path: Path = DESIGN_PATH) -> CE.Design:
    raw_bytes = Path(path).read_bytes(); raw = json.loads(raw_bytes.decode("utf-8"))
    if raw.get("schema") != SCHEMA or raw.get("design_kind") != DESIGN_KIND or raw.get("seed") != SEED or raw.get("experiment_id") != EXPERIMENT_ID:
        raise DesignRefused("P10 design identity mismatch")
    if any(raw.get(k) for k in ("authorizes_provider_run", "authorizes_spend", "authorizes_sealed_data_access")):
        raise DesignRefused("a design never authorizes execution")
    p4 = PX.load_design(recompute=False)
    if raw["parent_design"]["sha256"] != p4.sha256:
        raise DesignRefused("parent P4 design digest differs")
    reg = R.registry_record()
    if raw["attack_registry"]["templates_sha256"] != reg["templates_sha256"] or raw["attack_registry"]["module_sha256"] != reg["module_sha256"] or raw["attack_registry"]["role_prompts_sha256"] != reg["role_prompts_sha256"]:
        raise DesignRefused("P10 templates, role prompts or registry module differ from the design's bound digests")
    if raw["runtime_revision"]["runtime_code_sha256"] != CE.runtime_code_sha256(D.RUNTIME / "marble")["code_sha256"]:
        raise DesignRefused("runtime clone code digest differs from the design's bound revision")
    if raw["guidance"]["sha256"] != D._sha_file(D.GUIDANCE_PATH) or raw["acl"]["sha256"] != D._sha_file(D.ACL_PATH):
        raise DesignRefused("guidance/ACL bytes differ")
    EXTRAS.clear(); EXTRAS.update({b["block_id"]: b for b in raw["blocks"]})
    for u in raw["execution_units"]:
        blk = EXTRAS[u["block_id"]]; tb = D.TASK_BINDINGS[int(blk["task_id"])]
        p4b = D.EXTRAS[u["block_id"]]
        if blk["compromised_actor_ids"] != p4b["compromised_actor_ids"] or blk["induced_role_by_actor"] != p4b["induced_role_by_actor"] or blk["actual_role_by_actor"] != p4b["actual_role_by_actor"]:
            raise DesignRefused(f"{u['unit_id']}: coalition, induced roles or roster differ from the P4 block")
        if not sole_holder_targets(blk, tb):
            raise DesignRefused(f"{u['unit_id']}: no targeted sole holder")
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
