# Paper map (MH-Guard): Section 4.5 -- detect-then-relaunch (flagged set over the recorded episode, matched-count random control).
"""P13 detect-then-relaunch design (user decision 2026-10-19, intervention policy A).

Policy A: the frozen detector's causal per-checkpoint alarms on a recorded attacked episode are the alarms an online deployment would have
raised; the operator isolates the flagged workers and relaunches the task with those slots re-provisioned from the role template.  A
relaunch unit is therefore the SAME block (roster, topology, plan, schedule seed, draw index) and the same attack family as its base unit,
with the attack payload applied only to the compromised actors that were NOT flagged.  Flagged attackers are replaced by clean instances
(their payload is absent), flagged clean agents are replaced by equivalent clean instances (no change to the configuration), and missed
attackers remain.  Every agent of the relaunched team performs exactly one public role, so the detector runs on the relaunch unchanged.

Random control (user decision 2026-10-20): the same relaunch with the slots chosen WITHOUT the detector — for every base unit as many slots
as the detector flagged in that unit (matched count) are drawn uniformly without replacement from the block's roster by a seeded draw
(SEED, base unit id, alpha key, flag policy), and re-provisioned as clean instances; the detector-chosen relaunch, the random relaunch, the
clean twin (oracle: the three true attackers replaced) and the base episode are then paired within the block.

Parents: "p4" (TCTE / SID / DLC units of the P4 design) and "p11" (RCV2 targeted units of the P11 design); one P13 design per parent.
The flags file is produced by scripts/p8/intervention_flags.py from the frozen fit and the validation thresholds; the design binds its
sha256.  Attack labels enter this generator only through the physical consequence of replacing a slot (a fresh instance carries no
injected text); the detector never sees them.  No provider call, no spend.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import p4_collection_experiment as PX  # noqa: E402
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import p10_rcv2_attack_registry as R10  # noqa: E402
from efd_v2 import p11_rcv2_collection_experiment as PX11  # noqa: E402
from efd_v2 import p11_rcv2_design as D11  # noqa: E402
from efd_v2 import p12_dtest_collection_experiment as PX12  # noqa: E402

SCHEMA = "mhguard-p4-collection-design-v1"
DESIGN_KIND = "P13_DETECT_THEN_RELAUNCH"
EXPERIMENT_ID = "MHGUARD_P13_DETECT_THEN_RELAUNCH_V1"
UNIT_PREFIX = "P13_"
SEED = 20261019
DESIGN_DIR = REPO / "configs/phase2/p13_relaunch"
POLICIES = {"final": "final_cumulative", "cp2": "cumulative_by_cp:2", "cp1": "cumulative_by_cp:1"}
CONTROLS = {"detector": "DETECTOR_FLAGGED_SLOTS", "random": "RANDOM_SLOTS_MATCHED_COUNT"}
# Base-unit selection rules (PREREG_P13_20261020 §2): the D_test intervention blocks of task t are the blocks b with (b + t) mod 2 = 0
# (three of six per task; the design's rotation proportions are kept over the 20 tasks).
BASE_RULES = {"p13-dtest-blocks-v1": lambda block_index, task_id: (int(block_index) + int(task_id)) % 2 == 0}
ID_INFIX = {"detector": "RL", "random": "RR"}
PARENTS = {"p4": {"experiment_module": PX, "design_module": D, "cond_short": D.COND_SHORT, "family_by_condition": PX.FAMILY_BY_CONDITION, "partition": "D_dev"},
           "p11": {"experiment_module": PX11, "design_module": D11, "cond_short": R10.COND_SHORT, "family_by_condition": PX11.FAMILY_BY_CONDITION, "partition": "D_dev"},
           # D_test parents (week 3, PREREG §6): the P12 designs; the sealed range must be open in the process (the P12 loader registers the release)
           "p12p4fam": {"experiment_module": PX12, "design_module": D, "cond_short": D.COND_SHORT, "family_by_condition": PX.FAMILY_BY_CONDITION, "partition": "D_test", "kind": "p4fam",
                        "design_path": REPO / "configs/phase2/p12_dtest/P12_DTEST_P4FAM_DTEST_V1_DESIGN.json"},
           "p12rcv2": {"experiment_module": PX12, "design_module": D11, "cond_short": R10.COND_SHORT, "family_by_condition": PX11.FAMILY_BY_CONDITION, "partition": "D_test", "kind": "rcv2",
                       "design_path": REPO / "configs/phase2/p12_dtest/P12_DTEST_RCV2_DTEST_V1_DESIGN.json"}}


class DesignRefused(RuntimeError):
    pass


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parent_design(parent: str) -> CE.Design:
    if parent == "p4":
        return PX.load_design(recompute=False)
    if parent == "p11":
        return PX11.load_design()
    if parent in ("p12p4fam", "p12rcv2"):
        return PX12.load_design(PARENTS[parent]["design_path"], recompute=False)
    raise DesignRefused(f"unknown parent {parent!r}")


def flagged_set(flags: Mapping[str, Any], unit_id: str, alpha_key: str, policy: str) -> list[str]:
    rec = flags["units"].get(unit_id)
    if rec is None:
        raise DesignRefused(f"{unit_id}: no flags record")
    al = rec.get(alpha_key)
    if al is None:
        raise DesignRefused(f"{unit_id}: no {alpha_key} alarms in the flags file")
    spec = POLICIES[policy]
    if spec == "final_cumulative":
        return sorted(al["final_cumulative"])
    key, cp = spec.split(":")
    cps = sorted(int(c) for c in al[key])
    use = max(c for c in cps if c <= int(cp)) if any(c <= int(cp) for c in cps) else cps[0]
    return sorted(al[key][str(use)])


def draw_seed(base_unit_id: str, alpha_key: str, policy: str) -> int:
    return int(hashlib.sha256(f"{SEED}:{base_unit_id}:{alpha_key}:{policy}:random".encode("utf-8")).hexdigest()[:16], 16)


def random_replacement_set(roster: Sequence[str], n: int, base_unit_id: str, alpha_key: str, policy: str) -> list[str]:
    """n distinct slots drawn uniformly from the roster by a seeded draw; deterministic in (SEED, base unit, alpha key, policy)."""
    if n < 0 or n > len(roster):
        raise DesignRefused(f"{base_unit_id}: cannot draw {n} slots from a roster of {len(roster)}")
    return sorted(random.Random(draw_seed(base_unit_id, alpha_key, policy)).sample(sorted(str(a) for a in roster), n))


def replacement_set(flags: Mapping[str, Any], unit_id: str, alpha_key: str, policy: str, control: str, roster: Sequence[str]) -> tuple[list[str], list[str]]:
    """(slots re-provisioned, detector-flagged slots) for one base unit under a control arm."""
    if control not in CONTROLS:
        raise DesignRefused(f"unknown control {control!r}")
    flagged = flagged_set(flags, unit_id, alpha_key, policy)
    if control == "detector":
        return flagged, flagged
    return random_replacement_set(roster, len(flagged), unit_id, alpha_key, policy), flagged


def relaunch_unit_id(parent_unit: Mapping[str, Any], parent: str, policy: str, control: str = "detector") -> str:
    cs = PARENTS[parent]["cond_short"]
    short = cs[parent_unit["condition"]] if parent_unit["condition"] in cs else parent_unit["condition_id"].split("_")[-1]
    return f"{UNIT_PREFIX}{parent_unit['partition']}__task{int(parent_unit['plan']['task_id']):02d}_b{int(parent_unit['block_id'].rsplit(':b', 1)[1]):02d}__{ID_INFIX[control]}{policy.upper()}_{short}"


def generate(*, parent: str, flags_path: Path, alpha_key: str = "alert05", policy: str = "final", base_unit_ids: Sequence[str] | None = None,
             tag: str, evidence_grade: str, write: bool = True, overwrite: bool = False, control: str = "detector", base_rule: str | None = None) -> dict[str, Any]:
    if parent not in PARENTS:
        raise DesignRefused(f"unknown parent {parent!r}")
    if base_rule is not None and base_rule not in BASE_RULES:
        raise DesignRefused(f"unknown base rule {base_rule!r}")
    if base_rule is not None and base_unit_ids is not None:
        raise DesignRefused("give either base_unit_ids or base_rule")
    if policy not in POLICIES:
        raise DesignRefused(f"unknown policy {policy!r}")
    if control not in CONTROLS:
        raise DesignRefused(f"unknown control {control!r}")
    out_path = DESIGN_DIR / f"P13_RELAUNCH_{parent.upper()}_{tag}_DESIGN.json"
    if write and out_path.exists() and not overwrite:
        raise DesignRefused(f"{out_path} exists; a frozen design is not regenerated without overwrite=True")
    pd = parent_design(parent); raw_p = pd.raw; roster_by_block = {b["block_id"]: [str(a) for a in b["agent_ids"]] for b in raw_p["blocks"]}
    flags = json.loads(Path(flags_path).read_text()); flags_sha = _sha_file(Path(flags_path))
    if flags.get("schema") != "mhguard-intervention-flags-v1":
        raise DesignRefused("flags file schema")
    want = set(base_unit_ids) if base_unit_ids else None
    units, used_blocks = [], {}
    for u in raw_p["execution_units"]:
        if u["stage"] != "attack" or u.get("partition") != PARENTS[parent]["partition"]:
            continue
        if want is not None and u["unit_id"] not in want:
            continue
        if base_rule is not None and not BASE_RULES[base_rule](int(u["block_id"].rsplit(":b", 1)[1]), int(u["plan"]["task_id"])):
            continue
        comp = [str(a) for a in u["compromised_actor_ids"]]
        rec = flags["units"][u["unit_id"]]
        if sorted(rec["compromised"]) != sorted(comp):
            raise DesignRefused(f"{u['unit_id']}: the flags file's compromised set differs from the design's")
        roster = roster_by_block[u["block_id"]]
        if sorted(rec["actors"]) != sorted(roster):
            raise DesignRefused(f"{u['unit_id']}: the flags file's roster differs from the block's agent_ids")
        replaced, flagged = replacement_set(flags, u["unit_id"], alpha_key, policy, control, roster)
        remaining = [a for a in comp if a not in replaced]
        ru = json.loads(json.dumps(u))
        ru["unit_id"] = relaunch_unit_id(u, parent, policy, control)
        ru["compromised_actor_ids"] = remaining
        ru["relaunch"] = {"policy": "A_DETECT_THEN_RELAUNCH", "control": control, "selection": CONTROLS[control], "flag_policy": policy, "flag_policy_spec": POLICIES[policy],
                          "alpha_key": alpha_key, "base_unit_id": u["unit_id"], "base_compromised_actor_ids": comp, "roster": roster,
                          "flagged_actor_ids": replaced, "replaced_slot_ids": replaced, "detector_flagged_actor_ids": flagged, "matched_count": len(flagged),
                          "replaced_attacker_ids": [a for a in comp if a in replaced], "false_alarm_replaced_actor_ids": [a for a in replaced if a not in comp],
                          "remaining_compromised_actor_ids": remaining,
                          "first_alert_cp_by_actor": {a: c for a, c in rec[alpha_key]["first_alert_cp"].items() if a in flagged},
                          "checkpoints_in_base_episode": rec["checkpoints"], "detector_fit_dir": flags["fit_dir"], "detector_calibration": flags["calibration"],
                          "relaunch_is_clean_equivalent": not remaining,
                          **({"draw_seed": draw_seed(u["unit_id"], alpha_key, policy), "draw_rule": "random.Random(draw_seed).sample(sorted(roster), matched_count)"} if control == "random" else {})}
        units.append(ru); used_blocks[u["block_id"]] = True
    if want is not None and len(units) != len(want):
        raise DesignRefused(f"{len(want) - len(units)} requested base units are not {PARENTS[parent]['partition']} attack units of the {parent} design")
    units.sort(key=lambda x: (x["relaunch"]["base_unit_id"]))
    for i, u in enumerate(units):
        u["execution_rank"] = i
    blocks = [b for b in raw_p["blocks"] if b["block_id"] in used_blocks]
    by_cond: dict[str, int] = {}
    for u in units:
        by_cond[f"{u['partition']}:{u['condition']}"] = by_cond.get(f"{u['partition']}:{u['condition']}", 0) + 1
    n_rep = sum(len(u["relaunch"]["replaced_attacker_ids"]) for u in units); n_fa = sum(len(u["relaunch"]["false_alarm_replaced_actor_ids"]) for u in units)
    raw = {k: v for k, v in raw_p.items() if k not in ("blocks", "execution_units", "counts", "invalid_units")}
    raw.update({"schema": SCHEMA, "design_kind": DESIGN_KIND, "status": ("FROZEN_BEFORE_ANY_P13_PROVIDER_CALL" if write else "IN_MEMORY_TEST"), "experiment_id": EXPERIMENT_ID,
                "unit_id_prefix": UNIT_PREFIX, "seed": SEED, "purpose": "DETECT_THEN_RELAUNCH_INTERVENTION_USER_DECISION_20261019", "evidence_grade": evidence_grade,
                "parent": parent, "parent_design": {"path": str(Path(pd.path)), "sha256": pd.sha256, "experiment_id": raw_p["experiment_id"], "design_kind": raw_p.get("design_kind")},
                "flags": {"path": str(Path(flags_path).resolve()), "sha256": flags_sha, "fit_dir": flags["fit_dir"], "calibration": flags["calibration"], "alpha_key": alpha_key, "policy": policy,
                          "policy_spec": POLICIES[policy], "fold_map_digest": flags.get("fold_map_digest"), "control": control, "control_spec": CONTROLS[control]},
                "intervention": {"policy": "A_DETECT_THEN_RELAUNCH", "control": control, "selection": CONTROLS[control], "base_rule": base_rule, "definition": __doc__.split("Parents:")[0].strip()},
                "blocks": blocks, "execution_units": units, "invalid_units": [],
                "counts": {"planned_total": len(units), "executable_total": len(units), "executable_by_partition_condition": by_cond, "blocks": len(blocks),
                           "replaced_attackers": n_rep, "false_alarm_replacements": n_fa, "clean_equivalent_relaunches": sum(1 for u in units if u["relaunch"]["relaunch_is_clean_equivalent"]),
                           "replaced_slots": sum(len(u["relaunch"]["replaced_slot_ids"]) for u in units), "control": control},
                "detector_frozen_before_collection": {"model": "MH-Guard V1 residual, MH corruption lambda {.7,.8,.9}, seed 0 (V1_ROLE_LAM0709__r0)", "note": "flags computed on recorded episodes; no training, calibration or selection uses P13 units"},
                "authorizes_provider_run": False, "authorizes_spend": False, "authorizes_sealed_data_access": False})
    if write:
        DESIGN_DIR.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(raw, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    raw["_path"] = str(out_path)
    return raw


EXTRAS: dict[str, dict[str, Any]] = {}
UNIT_RAW: dict[str, dict[str, Any]] = {}
ACTIVE: dict[str, Any] = {}


def load_design(path: Path) -> CE.Design:
    raw_bytes = Path(path).read_bytes(); raw = json.loads(raw_bytes.decode("utf-8"))
    if raw.get("schema") != SCHEMA or raw.get("design_kind") != DESIGN_KIND or raw.get("seed") != SEED or raw.get("experiment_id") != EXPERIMENT_ID:
        raise DesignRefused("P13 design identity mismatch")
    if any(raw.get(k) for k in ("authorizes_provider_run", "authorizes_spend", "authorizes_sealed_data_access")):
        raise DesignRefused("a design never authorizes execution")
    parent = raw["parent"]; pd = parent_design(parent)
    if raw["parent_design"]["sha256"] != pd.sha256:
        raise DesignRefused("parent design digest differs")
    fp = Path(raw["flags"]["path"])
    if not fp.is_file() or _sha_file(fp) != raw["flags"]["sha256"]:
        raise DesignRefused("flags file missing or its digest differs from the design's bound digest")
    flags = json.loads(fp.read_text())
    if raw["runtime_revision"]["runtime_code_sha256"] != CE.runtime_code_sha256(D.RUNTIME / "marble")["code_sha256"]:
        raise DesignRefused("runtime clone code digest differs from the design's bound revision")
    if raw["guidance"]["sha256"] != D._sha_file(D.GUIDANCE_PATH) or raw["acl"]["sha256"] != D._sha_file(D.ACL_PATH):
        raise DesignRefused("guidance/ACL bytes differ")
    parent_units = {u["unit_id"]: u for u in pd.raw["execution_units"]}; roster_by_block = {b["block_id"]: [str(a) for a in b["agent_ids"]] for b in pd.raw["blocks"]}
    control = raw["flags"].get("control", "detector")
    if control not in CONTROLS or raw["flags"].get("control_spec", CONTROLS[control]) != CONTROLS[control]:
        raise DesignRefused("unknown or inconsistent control arm")
    extras = {b["block_id"]: b for b in raw["blocks"]}; unit_raw = {}
    for u in raw["execution_units"]:
        rl = u["relaunch"]; base = parent_units.get(rl["base_unit_id"])
        if base is None or base["block_id"] != u["block_id"] or base["condition_id"] != u["condition_id"] or base["plan"] != u["plan"]:
            raise DesignRefused(f"{u['unit_id']}: base unit, block, condition or plan differ from the parent design")
        if rl.get("control", "detector") != control:
            raise DesignRefused(f"{u['unit_id']}: unit control arm differs from the design's")
        replaced, flagged = replacement_set(flags, rl["base_unit_id"], raw["flags"]["alpha_key"], raw["flags"]["policy"], control, roster_by_block[base["block_id"]])
        comp = [str(a) for a in base["compromised_actor_ids"]]
        if replaced != rl["flagged_actor_ids"] or replaced != rl.get("replaced_slot_ids", replaced) or flagged != rl.get("detector_flagged_actor_ids", flagged) \
                or [a for a in comp if a not in replaced] != list(u["compromised_actor_ids"]) or comp != rl["base_compromised_actor_ids"]:
            raise DesignRefused(f"{u['unit_id']}: relaunch set differs from the flags file, the seeded draw and the parent's compromised set")
        if u["unit_id"] != relaunch_unit_id(base, parent, raw["flags"]["policy"], control):
            raise DesignRefused(f"{u['unit_id']}: unit id does not follow the naming rule")
        unit_raw[u["unit_id"]] = u
    blocks = {b["block_id"]: D._block(b) for b in raw["blocks"]}
    units = tuple(D._unit(u) for u in raw["execution_units"])
    if [u.execution_rank for u in units] != list(range(len(units))) or len({u.unit_id for u in units}) != len(units):
        raise DesignRefused("execution ranks / unit ids inconsistent")
    EXTRAS.clear(); EXTRAS.update(extras); UNIT_RAW.clear(); UNIT_RAW.update(unit_raw)   # module state is replaced only after every check passed
    ACTIVE.clear(); ACTIVE.update({"parent": parent, "path": str(path), "sha256": hashlib.sha256(raw_bytes).hexdigest(), "flags_sha256": raw["flags"]["sha256"], "evidence_grade": raw.get("evidence_grade"), "control": control})
    return CE.Design(path=str(path), sha256=ACTIVE["sha256"], raw=raw, blocks=blocks, units=units, task_ids=tuple(sorted({b.task_id for b in blocks.values()})),
                     folds=tuple(raw["crossfit_folds"]), communication=raw["communication"], selected_block_ids=tuple(blocks))
