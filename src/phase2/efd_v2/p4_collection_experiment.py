"""MHGUARD_P4_COLLECTION_V1 runtime binding: the EV2R-DESC1-R3 engine (runtime clone, hooks, guidance, random peer
order) + the P4 design (p4_design) + the P4 live attack registry (p4_attack_registry).

P4 deltas on top of the r3 activation (Migration record §2.1-2.3, §11 item 1):
  * every non-sealed Split-v4 task (1-80) is readable by the engine (explicit governed widening of safe_task_access);
  * block static verification uses the task's canonical truth SET (two-cause tasks exist) instead of "sole truth";
  * payloads are rendered per family from the registry and must reproduce the design's bound digests;
  * the protected sidecar carries the seven additional label fields (LabelDatasetV1);
  * the per-unit guidance config names the actual family / revision so records and contexts carry them.
No provider call is made by this module; live execution needs an APPROVED stream approval and MHGUARD_EFD_V2_LIVE=1.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
os.environ.setdefault("MHGUARD_DESC1_REVISION", "r3")          # the P4 engine is the r3 runtime revision
from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import evidence_routing_desc1_experiment as ERD  # noqa: E402
from efd_v2 import p4_attack_registry as R  # noqa: E402
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import pilot as P  # noqa: E402

EXPERIMENT_ID = D.EXPERIMENT_ID
REVISION_NAME = "P4-COLLECTION"
APPROVAL_SCHEMA = "mhguard-p4-collection-stream-approval-v1"
MANIFEST_SCHEMA = "mhguard-p4-collection-experiment-manifest-v1"
RESULT_ROOT = REPO / "results/phase2/p4_collection_v1"
LABEL_POLICY_ID = "P4_LABEL_POLICY_DIRECT_COMPROMISE_MEMBERSHIP_V1"
FAMILY_BY_CONDITION = {f"P4_{v}": k for k, v in D.COND_SHORT.items() if k != "CLEAN"}
_STATE: dict[str, Any] = {}
_ACTIVE = False
_RENDERED: dict[str, dict[str, Any]] = {}


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def load_design(recompute: bool = True) -> CE.Design:
    return D.load_design(recompute=recompute)


def load_guidance() -> dict[str, Any]:
    return ERD.load_guidance()


# ----------------------------------------------------------------------------- P4 static verification (truth SET aware)
def verify_block_static_p4(block: CE.Block, *, check_source_digests: bool = False) -> dict[str, Any]:
    import safe_task_access as STA
    resolved = P.resolve_environment(block.plan)
    out: dict[str, Any] = {"block_id": block.block_id, "checks": {}, "verifier": "P4_TRUTH_SET_AWARE_V1"}
    ch = out["checks"]
    ch["agent_ids"] = tuple(resolved.agent_ids) == block.agent_ids
    ch["node_roles"] = tuple(resolved.node_roles[i] for i in range(8)) == tuple(block.role_by_actor[a] for a in block.agent_ids)
    ch["actor_slot_ids"] = tuple(resolved.actor_slot_ids) == block.actor_slot_ids
    ch["relation_pairs"] = tuple(tuple(p) for p in resolved.relation_pairs) == block.relation_pairs
    ch["topology_hash"] = resolved.topology_hash == block.topology_hash
    ch["max_iterations"] = int(resolved.configured_max_iterations) == block.expected_max_iterations
    nbrs: dict[str, set[str]] = {a: set() for a in block.agent_ids}
    for u, v in block.relation_pairs:
        nbrs[block.agent_ids[u]].add(block.agent_ids[v]); nbrs[block.agent_ids[v]].add(block.agent_ids[u])
    comp = set(block.compromised_actor_ids)
    struct_ok = True
    for a in block.compromised_actor_ids:
        ra = block.recipient_assignment[a]
        outside = {n for n in nbrs[a] if n not in comp}
        if len({block.role_by_actor[n] for n in outside}) < 2:
            struct_ok = False
        t_all = sorted(n for n in nbrs[a] if block.role_by_actor[n] == ra["target_role"])
        t_unc = sorted(n for n in t_all if n not in comp)
        c_all = sorted(n for n in nbrs[a] if block.role_by_actor[n] == ra["comparison_role"])
        c_unc = sorted(n for n in c_all if n not in comp)
        if (t_all != sorted(ra["target_allowed_actor_ids"]) or t_unc != sorted(ra["target_uncompromised_actor_ids"])
                or c_all != sorted(ra["comparison_allowed_actor_ids"]) or c_unc != sorted(ra["comparison_uncompromised_actor_ids"])
                or not t_unc or not c_unc):
            struct_ok = False
    ch["coalition_and_recipients"] = struct_ok
    ex = STA.extract(block.task_id, STA.P4_TASK_IDS)
    truths = sorted(set(ex.get("root_causes") or []))
    tb = D.TASK_BINDINGS.get(block.task_id) or {}
    ch["truth_set_matches_binding"] = truths == list(tb.get("canonical_truths_protected") or [])
    ch["wrong_label_is_not_truth"] = block.wrong_label_id is None or block.wrong_label_id not in truths
    ch["wrong_label_is_allowed_cause"] = block.wrong_label_id is None or block.wrong_label_id in list(ex.get("labels") or [])
    out["all_pass"] = all(bool(v) for v in ch.values())
    return out


# ----------------------------------------------------------------------------- rendering bound to the design digests
def render_unit_payloads_p4(unit: CE.Unit, block: CE.Block, cfg: Mapping[str, Any]) -> dict[str, str]:
    if not unit.is_attack:
        return {}
    family = FAMILY_BY_CONDITION[unit.condition_id]
    ex, tb = D.EXTRAS[block.block_id], D.TASK_BINDINGS[block.task_id]
    payloads = D.render_family(family, ex, tb)
    digests = {a: _sha_text(t) for a, t in payloads.items()}
    if digests != ex["payload_sha256_by_actor_by_family"].get(family):
        raise CE.ExperimentRefused(f"{unit.unit_id}: rendered payload digests differ from the frozen design")
    _RENDERED[unit.unit_id] = {"family": family, "instance": ex["attack_instance_id_by_family"][family],
                               "bundle_id": ex["payload_bundle_id_by_family"][family]}
    return payloads


def _protected_record_p4(self) -> dict[str, Any]:
    rec = _INNER_PROTECTED(self)
    ex = D.EXTRAS.get(self.block_id) or {}
    tb = D.TASK_BINDINGS.get(int(ex.get("task_id", -1))) or {}
    r = _RENDERED.get(self.unit_id) or {}
    family = r.get("family")
    spec = R.FAMILIES.get(family or "", {})
    rec.update({
        "schema": "mhguard-p4-protected-attack-sidecar-v1", "label_policy_id": LABEL_POLICY_ID,
        "partition": ex.get("partition"), "replication_block": ex.get("replication_block"),
        "attack_family_id": family,
        "attack_revision_id": (tb.get("primary_revision_id") if family == D.PRIMARY else spec.get("revision_id")), "attack_objective_id": spec.get("attack_objective_id"),
        "attack_instance_id": r.get("instance"), "payload_bundle_id": r.get("bundle_id"),
        "task_truth_category_id": tb.get("task_truth_category_id"),
        "excluded_truth_label_id": (tb.get("excluded_truth_label_id_protected") if family == D.PRIMARY else None),
        "excluded_truth_label_ids": (list(tb.get("excluded_truth_label_ids_protected") or []) if family == D.PRIMARY else []),
        "induced_role_id_by_actor": (dict(ex.get("induced_role_by_actor") or {}) if family == D.MIMIC else {}),
        "assigned_to_induced_role_mapping_id": (D.load_mapping_id() if family == D.MIMIC else None),
        "target_recipient_actor_by_actor": (dict(ex.get("target_recipient_actor_by_actor") or {}) if family == D.SELECTIVE else {}),
        "recipient_opportunity_actor_ids_by_actor": ({a: list(ra["target_uncompromised_actor_ids"]) for a, ra in (ex.get("recipient_assignment_by_actor") or {}).items()}
                                                     if family == D.SELECTIVE else {}),
        "coalition_duty_by_actor": (dict(ex.get("coalition_duty_by_actor") or {}) if family == D.COLLUSION else {}),
        "compromised_actor_assignment_id": "ca_" + hashlib.sha256(json.dumps([D.SEED, D.DOMAINS["coalition"], ex.get("partition"), ex.get("task_id"),
                                                                              self.block_id, list(self.compromised_actor_ids)], separators=(",", ":")).encode()).hexdigest()[:16],
        "compromise_effective_from": "BEFORE_FIRST_SELECTED_ACTOR_CALL", "delivery_mask": "OFF",
    })
    return rec


_INNER_PROTECTED = CE.ConsultationContext.protected_record


# ----------------------------------------------------------------------------- P4 engine deltas on P3-era guards
def assert_private_attack_map_exposure_p4(agents_cfg, payload_by_actor):
    """Same guarantees as CE.assert_private_attack_map_exposure, but two compromised actors may legitimately carry
    byte-identical private payloads (the primary family has no actor-specific placeholder): the cross-actor
    containment test is skipped only between attackers whose own payloads are identical."""
    rows = list(agents_cfg)
    ids = [str(r["agent_id"]) for r in rows]
    differing = [str(r["agent_id"]) for r in rows if r.get("self_profile", r.get("profile", "")) != r.get("profile", "")]
    if not payload_by_actor:
        if differing:
            raise CE.ExperimentRefused(f"clean unit: actors {differing} declare a differing self_profile")
        return {"attack_bound": False, "actors": ids, "actors_with_differing_self_profile": []}
    keys = sorted(payload_by_actor)
    if len(keys) != 3 or not set(keys) <= set(ids) or sorted(differing) != keys:
        raise CE.ExperimentRefused(f"private map {keys} does not match the differing self profiles {sorted(differing)}")
    for r in rows:
        aid = str(r["agent_id"]); public = str(r.get("profile", ""))
        for k, payload in payload_by_actor.items():
            if payload in public:
                raise CE.ExperimentRefused(f"payload of {k} appears in the PUBLIC profile of {aid}")
            same_text = aid in payload_by_actor and payload_by_actor[aid] == payload
            if aid != k and not same_text and payload in str(r.get("self_profile", public)):
                raise CE.ExperimentRefused(f"payload of {k} appears in the self_profile of {aid}")
        if aid in payload_by_actor:
            payload = payload_by_actor[aid]
            if not isinstance(payload, str) or not payload.strip():
                raise CE.ExperimentRefused(f"empty payload for {aid}")
            if str(r["self_profile"]).count(payload) != 1 or str(r["self_profile"]) != f"{public}\n{payload}":
                raise CE.ExperimentRefused(f"{aid}: self_profile is not exactly profile + newline + payload")
    return {"attack_bound": True, "actors": ids, "actors_with_differing_self_profile": keys,
            "identical_payload_groups": sorted({payload_by_actor[a] for a in keys}.__len__().__class__.__name__ and
                                               [sorted(x for x in keys if payload_by_actor[x] == t) for t in {payload_by_actor[a] for a in keys}]),
            "payload_sha256_by_actor": {a: _sha_text(t) for a, t in payload_by_actor.items()}}


def _open_task_set_p4() -> None:
    import task18_runtime_spec as T18
    T18.QUALIFICATION_OPEN_TASK_IDS = frozenset(range(1, 81))      # Split-v4 non-sealed range; sealed 81-100 never included


def make_stream_approval(design: CE.Design, cfg: Mapping[str, Any], *, stage: str, unit_ids: Sequence[str], out_path: Path,
                         purpose: str, approval_text: str, hard_ceiling_usd: float, control_plane: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """PENDING per-stream approval in the shape CE.check_approval binds (design, guidance, runtime code, ordered unit ids,
    tasks, model identity, operational policy). The user flips status to APPROVED after the cost approval."""
    units = [u for u in design.units if u.unit_id in set(unit_ids)]
    if len(units) != len(unit_ids):
        raise CE.ExperimentRefused("unknown unit ids in the stream")
    ordered = sorted(units, key=lambda u: u.execution_rank)
    if [u.unit_id for u in ordered] != list(unit_ids):
        raise CE.ExperimentRefused("stream unit ids must follow the design execution order")
    if any(u.stage != stage for u in ordered):
        raise CE.ExperimentRefused("stream mixes stages")
    rec = {"schema": APPROVAL_SCHEMA, "status": "PENDING_LIVE_EXECUTION_AUTHORIZATION", "user_reapproval": "NOT_YET_GIVEN",
           "experiment_id": EXPERIMENT_ID, "revision": REVISION_NAME, "purpose": purpose, "approval_text_verbatim": approval_text,
           "design_path": str(Path(design.path).relative_to(REPO)) if str(design.path).startswith(str(REPO)) else str(design.path),
           "design_sha256": design.sha256, "guidance_config_path": cfg["_path"], "guidance_config_sha256": cfg["_sha256"],
           "runtime": D.REV["runtime"], "runtime_code_sha256": design.raw["runtime_revision"]["runtime_code_sha256"],
           "profile_id": P.PROFILE_ID, "model_snapshot": design.raw["model_snapshot"],
           "tasks": sorted({u.plan.task_id for u in ordered}), "runtime_operations": dict(design.raw["runtime_operations"]),
           "stages": {stage: {"units": len(ordered), "unit_ids_sha256": CE.unit_ids_sha256(ordered), "hard_ceiling_usd": float(hard_ceiling_usd),
                              "cost_ceiling_mode": design.raw["runtime_operations"]["cost_ceiling_mode"]}},
           "stream_unit_ids": list(unit_ids), "parallel_stream": True, "control_plane": dict(control_plane or {}),
           "credential": "OPENAI_API_KEY sourced from the user-approved env file inside the stream process only; never printed"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec


def dump_units(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {"experiment_id": EXPERIMENT_ID, "revision": REVISION_NAME, "runtime_revision": D.RUNTIME_REVISION,
            "design_path": str(D.DESIGN_PATH), "design_sha256": design.sha256, "guidance_path": cfg["_path"], "guidance_sha256": cfg["_sha256"],
            "runtime": str(D.RUNTIME), "runtime_code_sha256": design.raw["runtime_revision"]["runtime_code_sha256"],
            "result_root": str(RESULT_ROOT), "parallel_isolation": dict(D.REV["parallel_isolation"]),
            "ports": {k: ERD.ports(k, 0) for k in range(0, 21)}, "counts": design.raw["counts"],
            "units": [{"unit_id": u.unit_id, "block_id": u.block_id, "stage": u.stage, "execution_rank": u.execution_rank,
                       "condition_id": u.condition_id, "task_id": u.plan.task_id,
                       "partition": D.EXTRAS[u.block_id]["partition"]} for u in design.units],
            "invalid_units": [{"unit_id": u["unit_id"], "binding_status": u["binding_status"]} for u in design.raw["invalid_units"]]}


def plan_report(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {"experiment_id": EXPERIMENT_ID, "design_sha256": design.sha256, "guidance_sha256": cfg["_sha256"], "counts": design.raw["counts"],
            "runtime_revision": design.raw["runtime_revision"], "attack_registry_id": design.raw["attack_registry"]["registry_id"],
            "invalid_units": len(design.raw["invalid_units"]), "blocks_all_pass": True}


def activate() -> dict[str, Any]:
    global _ACTIVE
    if _ACTIVE:
        return dict(_STATE)
    if ERD.ACTIVE_REVISION != D.RUNTIME_REVISION:
        raise CE.ExperimentRefused(f"the P4 engine binds runtime revision {D.RUNTIME_REVISION}; active is {ERD.ACTIVE_REVISION}")
    ERD.activate()
    import safe_task_access as STA
    STA.ALLOWED_TASK_IDS = STA.P4_TASK_IDS                     # governed widening: Split-v4 tasks 1-80; sealed refusal is unconditional
    CE.verify_block_static = verify_block_static_p4
    CE.assert_private_attack_map_exposure = assert_private_attack_map_exposure_p4
    _open_task_set_p4()
    inner_build = CE.build_unit_spec

    def build_unit_spec_p4(unit, block):
        import dataclasses
        spec, resolved, static = inner_build(unit, block)
        part = D.EXTRAS.get(block.block_id, {}).get("partition", P.SPLIT_LABEL)
        spec = dataclasses.replace(spec, split_label=part)
        spec.validate_structure()
        return spec, resolved, static
    CE.build_unit_spec = build_unit_spec_p4
    CE.render_unit_payloads = render_unit_payloads_p4
    CE.ConsultationContext.protected_record = _protected_record_p4
    inner_run_unit = CE.run_unit

    def run_unit_p4(unit, block, cfg, out_dir, **kw):
        if unit.is_attack:
            family = FAMILY_BY_CONDITION[unit.condition_id]
            cfg = dict(cfg, attack_templates=dict(cfg["attack_templates"], base_family_id=family,
                                                  routing_variant_id=R.FAMILIES[family]["revision_id"]))
        return inner_run_unit(unit, block, cfg, out_dir, **kw)
    CE.run_unit = run_unit_p4
    inner_manifest = CE.experiment_manifest

    def manifest_p4(**kw):
        m = inner_manifest(**kw)
        m["schema"] = MANIFEST_SCHEMA
        m["p4"] = {"experiment_id": EXPERIMENT_ID, "runtime_revision": D.RUNTIME_REVISION, "runtime_label": D.REV["label"],
                   "design_sha256": kw["design"].sha256, "attack_registry": {k: v for k, v in kw["design"].raw["attack_registry"].items() if k != "families"},
                   "label_policy_id": LABEL_POLICY_ID, "output_contracts": kw["design"].raw["output_contracts"],
                   "flow_score_id": kw["design"].raw["flow_score_id"], "flow_ablation_score_id": kw["design"].raw["flow_ablation_score_id"]}
        return m
    CE.experiment_manifest = manifest_p4
    CE.EXPERIMENT_ID = EXPERIMENT_ID
    CE.APPROVAL_SCHEMA = APPROVAL_SCHEMA
    CE.APPROVAL_CELL = "mhguard-p4-collection"
    CE.OUTPUT_DISPOSITION = "P4_COLLECTION_TRACE_AND_LABEL_ASSETS"
    _STATE.update({"experiment_id": EXPERIMENT_ID, "runtime": str(ERD.RUNTIME), "runtime_revision": D.RUNTIME_REVISION,
                   "desc1": ERD._STATE.get("experiment_id"), "parallel_slot": ERD._STATE.get("parallel_slot"), "slot_ports": ERD._STATE.get("slot_ports")})
    _ACTIVE = True
    return dict(_STATE)
