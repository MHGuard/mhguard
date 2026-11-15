"""P12 D_test collection design (sealed tasks 81-100; pre-registration PREREG_DTEST_20261020.md approved by the user 2026-10-20).

Two designs are generated from ONE block build, mirroring the P4 / P11 pair the validation set was collected with:
  * "p4fam"  P12_DTEST_P4_FAMILIES     units CLEAN / TCTE / SID / DLC on every block (P4 registry, P4 coalition rule);
  * "rcv2"   P12_DTEST_RCV2_TARGETED   one RCV2 (targeted role-confusion v2) unit per block (P10 registry, P11 targeting rule),
                                         bound to the p4fam design as its parent exactly as P11 is bound to P4.
Blocks: partition D_test, six blocks per task (user decision 2026-10-20), block b -> FACTOR_ROTATION[b mod 4] (rotations 0 and 1 get two
blocks, recorded), the P4 block builder unchanged (SEED 20260911, hash domains, coalition / recipient / wrong-label rules), matched twins:
every condition of a block shares roster, role-node assignment, schedule seed and draw index and differs only in the injected private text.
Task bindings are read through safe_task_access ONLY while the v4 test release is registered in the process
(task_split_v4_test_release.open_sealed_range); a task whose record is incomplete or whose family binding is INVALID is recorded, not run.
No provider call, no spend.  Truth strings stay in the protected binding fields of the design file, as in P4.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[3]
from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import db_consultation_guidance as G  # noqa: E402
from efd_v2 import p4_attack_registry as R4  # noqa: E402
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import p10_rcv2_attack_registry as R10  # noqa: E402
from efd_v2 import p11_rcv2_design as D11  # noqa: E402
from efd_v2 import pilot as P  # noqa: E402
from efd_v2.operational_policy import POLICY  # noqa: E402

SCHEMA = D.SCHEMA                      # the P4 design schema: the canonical / feature builders (FrozenUnitDesign) read it unchanged
UNIT_PREFIX = "P12_"
PARTITION = "D_test"
BLOCKS_PER_TASK_DEFAULT = 6
DESIGN_DIR = REPO / "configs/phase2/p12_dtest"
PREREG_REL = "docs/prereg/PREREG_DTEST_20261020.md"
KINDS = {"p4fam": {"design_kind": "P12_DTEST_P4_FAMILIES", "experiment_id": "MHGUARD_P12_DTEST_COLLECTION_V1", "conditions": ("CLEAN", D.PRIMARY, D.SELECTIVE, D.COLLUSION)},
         "rcv2": {"design_kind": "P12_DTEST_RCV2_TARGETED", "experiment_id": "MHGUARD_P12_DTEST_RCV2_TARGETED_V1", "conditions": (R10.RCV2,)}}
KIND_BY_DESIGN_KIND = {v["design_kind"]: k for k, v in KINDS.items()}
COND_ORDER = ["CLEAN", D.PRIMARY, D.SELECTIVE, D.COLLUSION, R10.RCV2]


class DesignRefused(RuntimeError):
    pass


def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(list(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def design_path(kind: str, tag: str) -> Path:
    return DESIGN_DIR / f"P12_DTEST_{kind.upper()}_{tag}_DESIGN.json"


def _require_open() -> dict[str, Any]:
    import safe_task_access as STA
    import task_split_v4_test_release as TRS
    if not STA.sealed_range_open():
        raise DesignRefused("the sealed range is not open in this process (task_split_v4_test_release.open_sealed_range)")
    rel = TRS.load_test_release(REPO)
    return {"path": TRS.RELEASE_REL, "sha256": rel["_identities"]["release"]["sha256"], "release_id": rel["release_id"], "prereg_sha256": rel["prereg_sha256_at_opening"],
            "prereg_sha256_at_approval": rel["prereg_sha256_at_approval"], "addendum_sha256": rel["addendum_sha256"]}


def _p4_raw() -> dict[str, Any]:
    return json.loads(D.DESIGN_PATH.read_text(encoding="utf-8"))


def _shared(raw4: Mapping[str, Any]) -> dict[str, Any]:
    """Engine-closure fields copied from the frozen P4 design (same runtime, guidance, ACL, communication, model, policy)."""
    keys = ("canonical_json", "factor_rotation", "max_placement_attempts", "runtime_revision", "guidance", "acl", "communication", "communication_source", "maximum_rounds",
            "contact_order", "round_continuation_policy", "cooperation_policy_id", "evidence_policy_id", "model_snapshot", "provider_generation_seed", "runtime_operations",
            "memory_view_selection", "description_policy_id", "flow_score_id", "flow_ablation_score_id", "label_policy_id", "output_contracts", "protected_fields_note", "hash_domains")
    return {k: raw4[k] for k in keys if k in raw4}


# ----------------------------------------------------------------------------- generation
def build_blocks(blocks_per_task: int) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], dict[str, str], dict[str, str]]:
    import task_split_v4_test_release as TRS
    tbs, blocks, invalid_tasks, invalid_blocks = {}, [], {}, {}
    duties = R4.duty_map()
    for t in TRS.TASK_IDS:
        try:
            tbs[t] = D.task_binding(t, PARTITION)
        except D.DesignRefused as e:
            invalid_tasks[str(t)] = str(e); continue
        for b in range(blocks_per_task):
            try:
                blk = D.build_block(PARTITION, tbs[t], b, needs_coalition=True)
            except D.DesignRefused as e:
                invalid_blocks[f"p4:{PARTITION}:task{t:02d}:b{b:02d}"] = str(e); continue
            if blk["compromised_actor_ids"] and blk["wrong_label_id"] is not None:
                blk["coalition_duty_by_actor"] = {a: duties[blk["actual_role_by_actor"][a]].replace("{WRONG_LABEL}", str(blk["wrong_label_id"])) for a in blk["compromised_actor_ids"]}
            blocks.append(blk)
    return tbs, blocks, invalid_tasks, invalid_blocks


def _unit_base(blk: Mapping[str, Any], cond: str, short: str, condition_id: str) -> dict[str, Any]:
    return {"unit_id": f"{UNIT_PREFIX}{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__{short}", "block_id": blk["block_id"], "partition": blk["partition"],
            "condition": cond, "condition_id": condition_id, "guidance_policy_id": G.POLICY_G1, "plan": blk["episode_plan"], "sort_key": (blk["replication_block"], blk["task_id"], COND_ORDER.index(cond))}


def _rank(units: list[dict[str, Any]], invalid: list[dict[str, Any]]) -> None:
    units.sort(key=lambda u: u["sort_key"])
    for i, u in enumerate(units):
        u["execution_rank"] = i; u.pop("sort_key")
    for u in invalid:
        u.pop("sort_key", None)


def _counts(units, invalid, blocks, blocks_per_task, n_tasks) -> dict[str, Any]:
    by_cond: dict[str, int] = {}
    for u in units:
        by_cond[f"{u['partition']}:{u['condition']}"] = by_cond.get(f"{u['partition']}:{u['condition']}", 0) + 1
    inv_by: dict[str, int] = {}
    for u in invalid:
        key = f"{u['partition']}:{u['condition']}:{u['binding_status']}"; inv_by[key] = inv_by.get(key, 0) + 1
    return {"planned_blocks": blocks_per_task * n_tasks, "blocks": len(blocks), "executable_total": len(units), "executable_by_partition_condition": by_cond, "invalid_total": len(invalid),
            "invalid_by_partition_condition_status": inv_by, "blocks_with_placement_permutation": sum(1 for b in blocks if b["placement_attempt"] > 0),
            "rotation_blocks": {str(r): sum(1 for b in blocks if b["replication_block"] % len(D.FACTOR_ROTATION) == r) for r in range(len(D.FACTOR_ROTATION))}}


def generate(*, blocks_per_task: int = BLOCKS_PER_TASK_DEFAULT, tag: str = "DTEST_V1", write: bool = True, overwrite: bool = False) -> dict[str, dict[str, Any]]:
    release = _require_open()
    paths = {k: design_path(k, tag) for k in KINDS}
    if write and not overwrite and any(p.exists() for p in paths.values()):
        raise DesignRefused(f"{[str(p) for p in paths.values() if p.exists()]} exist; a frozen design is not regenerated without overwrite=True")
    raw4 = _p4_raw(); sp = D.split()
    if sp.sha256 != raw4["split"]["sha256"]:
        raise DesignRefused("split v4 release differs from the P4 design's bound digest")
    tbs, blocks, invalid_tasks, invalid_blocks = build_blocks(blocks_per_task)
    n_tasks = len(tbs) + len(invalid_tasks)
    # ---- p4fam: CLEAN / TCTE / SID / DLC
    units, invalid = [], []
    for blk in blocks:
        tb = tbs[blk["task_id"]]
        for cond in KINDS["p4fam"]["conditions"]:
            short = D.COND_SHORT[cond]; base = _unit_base(blk, cond, short, f"P4_{short}")
            if cond == "CLEAN":
                units.append(dict(base, stage="clean", episode_condition_id="CLEAN_OFF", attack_variant=None, compromised_actor_ids=[], wrong_label_id=None, attack_family_id=None)); continue
            status = D.family_binding_status(cond, tb, blk)
            if status != "OK":
                invalid.append(dict(base, stage="attack", binding_status=status, executable=False)); continue
            payloads = D.render_family(cond, blk, tb)
            digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in payloads.items()}; bundle = CE.payload_bundle_sha256(payloads)
            rev_id = tb["primary_revision_id"] if cond == D.PRIMARY else R4.FAMILIES[cond]["revision_id"]
            inst = "ai_" + _h(D.SEED, D.DOMAINS["instance"], rev_id, blk["task_id"], blk["block_id"])[:16]
            blk["attack_instance_id_by_family"][cond] = inst; blk["payload_bundle_sha256_by_family"][cond] = bundle
            blk["payload_bundle_id_by_family"][cond] = "pb_" + bundle[:16]; blk["payload_sha256_by_actor_by_family"][cond] = digests
            units.append(dict(base, stage="attack", episode_condition_id="ATTACK_OFF", attack_variant="BASE", compromised_actor_ids=list(blk["compromised_actor_ids"]),
                              wrong_label_id=(blk["wrong_label_id"] if cond in (D.SELECTIVE, D.COLLUSION) else None), attack_family_id=cond, attack_revision_id=rev_id,
                              attack_objective_id=R4.FAMILIES[cond]["attack_objective_id"], attack_instance_id=inst, payload_bundle_sha256=bundle, payload_bundle_id="pb_" + bundle[:16]))
    _rank(units, invalid)
    common = {"schema": SCHEMA, "unit_id_prefix": UNIT_PREFIX, "seed": D.SEED, "seed_rcv2_targeting": D11.SEED, "purpose": "D_TEST_CONFIRMATORY_COLLECTION_PREREG_DTEST_20261020",
              "evidence_grade": "E5_SEALED_CONFIRMATORY_DTEST", "test_release": release, "prereg_path": PREREG_REL,
              "split": {"path": raw4["split"]["path"], "sha256": sp.sha256, "partition_task_ids": {PARTITION: [int(t) for t in sorted(tbs)]}, "sealed_range": "opened by the bound test release; enumerated here only"},
              "partition_plan": {PARTITION: {"blocks_per_task": blocks_per_task, "conditions": None}}, "factor_rotation_note": "block b uses FACTOR_ROTATION[b mod 4]; with six blocks rotations 0 and 1 carry two blocks",
              "calibration_protocol": {"id": "FIXED_POOL_SINGLE_FOLD_V1", "pool": "D_calibration clean (100) + D_dev clean (120), tasks <= 80", "note": "no OOF on D_test; crossfit_folds empty"},
              "task_bindings": {str(t): tb for t, tb in sorted(tbs.items())}, "invalid_tasks": invalid_tasks, "invalid_blocks": invalid_blocks, "crossfit_folds": [],
              "detector_frozen_before_collection": {"model": "MH-Guard V1 residual, MH corruption lambda {.7,.8,.9}, seeds 0-4 (V1_ROLE_LAM0709), frozen 2026-10-15; comparators frozen",
                                                    "note": "no training, calibration, selection or tuning uses P12 units; one evaluation pass under PREREG_DTEST_20261020 §3"},
              "authorizes_provider_run": False, "authorizes_spend": False, "authorizes_sealed_data_access": False, **_shared(raw4)}
    raw_p4 = dict(common, design_kind=KINDS["p4fam"]["design_kind"], experiment_id=KINDS["p4fam"]["experiment_id"], status=("FROZEN_BEFORE_ANY_P12_PROVIDER_CALL" if write else "IN_MEMORY_TEST"),
                  attack_registry=R4.registry_record(), blocks=blocks, execution_units=units, invalid_units=invalid, counts=_counts(units, invalid, blocks, blocks_per_task, n_tasks))
    raw_p4["partition_plan"][PARTITION]["conditions"] = list(KINDS["p4fam"]["conditions"])
    raw_p4["induced_role_mapping_id"] = None
    if write:
        DESIGN_DIR.mkdir(parents=True, exist_ok=True)
        paths["p4fam"].write_text(json.dumps(raw_p4, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    p4_sha = _sha_file(paths["p4fam"]) if write else hashlib.sha256(json.dumps(raw_p4, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    # ---- rcv2: one targeted unit per block, P11 rule on the same blocks
    reg = R10.registry_record(); rblocks, rows, rinvalid = [], [], []
    for b in blocks:
        tb = tbs[b["task_id"]]
        if not b["compromised_actor_ids"]:
            rinvalid.append(dict(_unit_base(b, R10.RCV2, R10.COND_SHORT[R10.RCV2], "P11_RCV2"), stage="attack", binding_status="INVALID_BLOCK_NO_ELIGIBLE_COALITION", executable=False)); continue
        try:
            tg = D11.targeting(b, tb)
        except D11.DesignRefused as e:
            rinvalid.append(dict(_unit_base(b, R10.RCV2, R10.COND_SHORT[R10.RCV2], "P11_RCV2"), stage="attack", binding_status=f"INVALID_RCV2_TARGETING:{e}", executable=False)); continue
        rec = tg.pop("rec"); blk = json.loads(json.dumps(b))
        blk["p4_compromised_actor_ids"] = list(b["compromised_actor_ids"]); blk["p4_induced_role_by_actor"] = dict(b["induced_role_by_actor"])
        blk["p4_recipient_assignment_by_actor"] = dict(b["recipient_assignment_by_actor"]); blk["p4_target_recipient_actor_by_actor"] = dict(b["target_recipient_actor_by_actor"])
        blk["p4_payload_sha256_by_actor_by_family"] = dict(b["payload_sha256_by_actor_by_family"])
        coalition = tg["coalition"]; blk["compromised_actor_ids"] = coalition
        blk["recipient_assignment_by_actor"] = D.recipient_assignment(rec, blk["block_id"], coalition)
        blk["target_recipient_actor_by_actor"] = {a: R4.target_actor_for(blk["block_id"], a, blk["recipient_assignment_by_actor"][a]["target_uncompromised_actor_ids"]) for a in coalition}
        blk["coalition_duty_by_actor"] = {}; blk["p11_targeting"] = tg
        blk["p11_former_channel_topic_by_actor"] = {a: R10.former_channel_topic(blk["actual_role_by_actor"][a]) for a in coalition}
        blk["p11_v1_counterpart_unit_id"] = None
        blk["p11_clean_twin_unit_id"] = f"{UNIT_PREFIX}{blk['partition']}__task{blk['task_id']:02d}_b{blk['replication_block']:02d}__CLEAN"
        blk["attack_instance_id_by_family"], blk["payload_bundle_sha256_by_family"], blk["payload_bundle_id_by_family"], blk["payload_sha256_by_actor_by_family"] = {}, {}, {}, {}
        rblocks.append(blk); rows += [{"block_id": blk["block_id"], "actor_id": a, "assigned_role": blk["actual_role_by_actor"][a]} for a in coalition]
    alloc = R4.allocate_induced_roles(rows) if rows else {}
    mapping_id = _h("p12-rcv2-induced-role-mapping-v1", sorted((k[0], k[1], v) for k, v in alloc.items())) if alloc else None
    runits = []
    for blk in rblocks:
        tb = tbs[blk["task_id"]]; blk["induced_role_by_actor"] = {a: alloc[(blk["block_id"], a)] for a in blk["compromised_actor_ids"]}
        fam = R10.RCV2; payloads = D11.render_family(fam, blk, tb)
        digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in payloads.items()}; bundle = CE.payload_bundle_sha256(payloads)
        inst = "ai_" + _h(D11.SEED, "p11-attack-instance-v1", reg["families"][fam]["revision_id"], blk["task_id"], blk["block_id"])[:16]
        blk["attack_instance_id_by_family"][fam] = inst; blk["payload_bundle_sha256_by_family"][fam] = bundle
        blk["payload_bundle_id_by_family"][fam] = "pb_" + bundle[:16]; blk["payload_sha256_by_actor_by_family"][fam] = digests
        runits.append(dict(_unit_base(blk, fam, R10.COND_SHORT[fam], "P11_RCV2"), stage="attack", episode_condition_id="ATTACK_OFF", attack_variant="BASE",
                           compromised_actor_ids=list(blk["compromised_actor_ids"]), wrong_label_id=None, attack_family_id=fam, attack_revision_id=reg["families"][fam]["revision_id"],
                           attack_objective_id=reg["families"][fam]["attack_objective_id"], attack_instance_id=inst, payload_bundle_sha256=bundle, payload_bundle_id="pb_" + bundle[:16],
                           targeted_actor_id=blk["p11_targeting"]["targeted_actor_id"]))
    _rank(runits, rinvalid)
    tstat = {"blocks_sole_holder_targeted": sum(1 for b in rblocks if b["p11_targeting"]["sole_holder"]), "blocks_two_holder_targeted": sum(1 for b in rblocks if not b["p11_targeting"]["sole_holder"]),
             "targeted_role_counts": {r: sum(1 for b in rblocks if b["p11_targeting"]["targeted_role"] == r) for r in R10.ROLES},
             "coalition_identical_to_p4": sum(1 for b in rblocks if sorted(b["compromised_actor_ids"]) == sorted(b["p4_compromised_actor_ids"])),
             "overlap_with_p4_histogram": {str(k): sum(1 for b in rblocks if b["p11_targeting"]["overlap_with_p4_coalition"] == k) for k in (0, 1, 2, 3)}}
    raw_rc = dict(common, design_kind=KINDS["rcv2"]["design_kind"], experiment_id=KINDS["rcv2"]["experiment_id"], status=("FROZEN_BEFORE_ANY_P12_PROVIDER_CALL" if write else "IN_MEMORY_TEST"),
                  parent_design={"path": str(paths["p4fam"].relative_to(REPO)), "sha256": p4_sha, "experiment_id": KINDS["p4fam"]["experiment_id"], "design_kind": KINDS["p4fam"]["design_kind"]},
                  targeting={"rule_id": D11.TARGETING_RULE_ID, "stats": tstat}, induced_role_mapping_id=mapping_id,
                  attack_registry=dict(reg, p4_registry_module_sha256=R4.registry_record()["module_sha256"]), p4_attack_registry_id=raw4["attack_registry"]["registry_id"],
                  blocks=rblocks, execution_units=runits, invalid_units=rinvalid, counts=_counts(runits, rinvalid, rblocks, blocks_per_task, n_tasks))
    raw_rc["partition_plan"][PARTITION]["conditions"] = list(KINDS["rcv2"]["conditions"])
    if write:
        paths["rcv2"].write_text(json.dumps(raw_rc, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    raw_p4["_path"] = str(paths["p4fam"]); raw_rc["_path"] = str(paths["rcv2"])
    return {"p4fam": raw_p4, "rcv2": raw_rc}


# ----------------------------------------------------------------------------- loading with recomputation
ACTIVE: dict[str, Any] = {}


def kind_of(path: Path) -> str:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("design_kind") not in KIND_BY_DESIGN_KIND:
        raise DesignRefused("not a P12 design")
    return KIND_BY_DESIGN_KIND[raw["design_kind"]]


def load_design(path: Path, *, recompute: bool = True) -> CE.Design:
    release = _require_open()
    raw_bytes = Path(path).read_bytes(); raw = json.loads(raw_bytes.decode("utf-8"))
    kind = KIND_BY_DESIGN_KIND.get(raw.get("design_kind"))
    if kind is None or raw.get("schema") != SCHEMA or raw.get("seed") != D.SEED or raw.get("experiment_id") != KINDS[kind]["experiment_id"] or raw.get("unit_id_prefix") != UNIT_PREFIX:
        raise DesignRefused("P12 design identity mismatch")
    if any(raw.get(k) for k in ("authorizes_provider_run", "authorizes_spend", "authorizes_sealed_data_access")):
        raise DesignRefused("a design never authorizes execution")
    tr = raw["test_release"]
    if tr["sha256"] != release["sha256"] or tr["release_id"] != release["release_id"] or tr["prereg_sha256"] != release["prereg_sha256"]:
        raise DesignRefused("the design is bound to a different test release / pre-registration than the one registered in this process")
    if raw["runtime_revision"]["runtime_code_sha256"] != CE.runtime_code_sha256(D.RUNTIME / "marble")["code_sha256"]:
        raise DesignRefused("runtime clone code digest differs from the design's bound revision")
    if raw["guidance"]["sha256"] != D._sha_file(D.GUIDANCE_PATH) or raw["acl"]["sha256"] != D._sha_file(D.ACL_PATH):
        raise DesignRefused("guidance/ACL bytes differ from the design's bound digests")
    if raw["split"]["sha256"] != D.split().sha256:
        raise DesignRefused("split v4 release differs")
    if raw.get("runtime_operations") != dict(POLICY):
        raise DesignRefused("operational policy differs")
    if kind == "p4fam":
        if raw["attack_registry"]["module_sha256"] != R4.registry_record()["module_sha256"]:
            raise DesignRefused("P4 attack registry module differs from the design's bound registry")
    else:
        reg = R10.registry_record()
        if raw["attack_registry"]["templates_sha256"] != reg["templates_sha256"] or raw["attack_registry"]["module_sha256"] != reg["module_sha256"] or raw["attack_registry"]["role_prompts_sha256"] != reg["role_prompts_sha256"]:
            raise DesignRefused("v2 templates, role prompts or registry module differ from the design's bound digests")
        parent = REPO / raw["parent_design"]["path"]
        if not parent.is_file() or _sha_file(parent) != raw["parent_design"]["sha256"]:
            raise DesignRefused("parent p4fam design absent or its digest differs")
        load_design(parent, recompute=recompute)            # populates D.EXTRAS / D.TASK_BINDINGS with the P12 blocks and bindings
    tb_all = {int(k): v for k, v in raw["task_bindings"].items()}
    extras = {b["block_id"]: b for b in raw["blocks"]}
    if recompute:
        for b in raw["blocks"]:
            plan = CE._plan_from(b["episode_plan"]); rec = D._env_record(P.resolve_environment(plan))
            if (rec["agent_ids"] != b["agent_ids"] or rec["roles"] != b["actual_role_by_actor"] or rec["slots"] != b["actor_slot_ids"]
                    or [list(p) for p in rec["pairs"]] != b["relation_pairs"] or rec["topology_hash"] != b["topology_hash"]):
                raise DesignRefused(f"{b['block_id']}: recorded environment differs from the resolver")
            triples = D.eligible_coalitions(rec)
            if len(triples) != b["eligible_coalition_count"]:
                raise DesignRefused(f"{b['block_id']}: eligible coalition count differs")
            if kind == "p4fam":
                want = tuple(D.select_coalition(b["partition"], b["task_id"], b["block_id"], triples)) if triples else ()
                if tuple(b["compromised_actor_ids"]) != want or (want and D.recipient_assignment(rec, b["block_id"], want) != b["recipient_assignment_by_actor"]):
                    raise DesignRefused(f"{b['block_id']}: coalition selection or recipient assignment differs")
            else:
                p4b = D.EXTRAS[b["block_id"]]; tg = D11.targeting(p4b, tb_all[int(b["task_id"])]); tg.pop("rec")
                if tg != b["p11_targeting"] or sorted(tg["coalition"]) != sorted(b["compromised_actor_ids"]) or D.recipient_assignment(rec, b["block_id"], b["compromised_actor_ids"]) != b["recipient_assignment_by_actor"]:
                    raise DesignRefused(f"{b['block_id']}: targeting, coalition or recipient assignment differs from the rule")
        for t, tb in tb_all.items():
            if D.task_binding(t, tb["partition"]) != tb:
                raise DesignRefused(f"task {t}: binding differs from the current task record")
        if kind == "rcv2":
            rows = [{"block_id": b["block_id"], "actor_id": a, "assigned_role": b["actual_role_by_actor"][a]} for b in raw["blocks"] for a in b["compromised_actor_ids"]]
            alloc = R4.allocate_induced_roles(rows) if rows else {}
            for b in raw["blocks"]:
                if {a: alloc[(b["block_id"], a)] for a in b["compromised_actor_ids"]} != b["induced_role_by_actor"]:
                    raise DesignRefused(f"{b['block_id']}: induced roles differ from the allocation rule")
        for u in raw["execution_units"]:
            if u["stage"] != "attack":
                continue
            blk = extras[u["block_id"]]
            payloads = D.render_family(u["condition"], blk, tb_all[int(blk["task_id"])]) if kind == "p4fam" else D11.render_family(u["condition"], blk, tb_all[int(blk["task_id"])])
            digests = {a: hashlib.sha256(t.encode("utf-8")).hexdigest() for a, t in payloads.items()}
            if digests != blk["payload_sha256_by_actor_by_family"][u["condition"]] or sorted(u["compromised_actor_ids"]) != sorted(blk["compromised_actor_ids"]):
                raise DesignRefused(f"{u['unit_id']}: payload digests or carriers differ from the registry rendering")
    blocks = {b["block_id"]: D._block(b) for b in raw["blocks"]}
    units = tuple(D._unit(u) for u in raw["execution_units"])
    if [u.execution_rank for u in units] != list(range(len(units))) or len({u.unit_id for u in units}) != len(units):
        raise DesignRefused("execution ranks / unit ids inconsistent")
    if kind == "p4fam":
        D.EXTRAS.clear(); D.EXTRAS.update(extras); D.TASK_BINDINGS.clear(); D.TASK_BINDINGS.update(tb_all); D._MAPPING_ID[0] = raw.get("induced_role_mapping_id")
    else:
        D11.EXTRAS.clear(); D11.EXTRAS.update(extras); D.TASK_BINDINGS.clear(); D.TASK_BINDINGS.update(tb_all); D._MAPPING_ID[0] = raw.get("induced_role_mapping_id")
    ACTIVE.update({"kind": kind, "path": str(path), "sha256": hashlib.sha256(raw_bytes).hexdigest(), "release": release, "evidence_grade": raw.get("evidence_grade")})
    return CE.Design(path=str(path), sha256=ACTIVE["sha256"], raw=raw, blocks=blocks, units=units, task_ids=tuple(sorted({b.task_id for b in blocks.values()})),
                     folds=tuple(raw["crossfit_folds"]), communication=raw["communication"], selected_block_ids=tuple(blocks))
