"""MHGUARD_P11_ROLE_CONFUSION_V2_TARGETED_V1 runtime binding: the P4 engine activation (r3 runtime + P4 deltas) plus the P10 deltas.

P11 deltas: payloads rendered from the v2 registry and checked against the P11 design digests; the protected sidecar carries the
v2 family, the per-actor induced roles (unchanged from the P4 block), the targeted sole holder(s) and the former-channel topic
per attacker; persistent private self_profile delivery exactly as the P4 families (no round switch).
No provider call is made by this module; live execution needs an APPROVED stream approval and MHGUARD_EFD_V2_LIVE=1.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
os.environ.setdefault("MHGUARD_DESC1_REVISION", "r3")
from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import evidence_routing_desc1_experiment as ERD  # noqa: E402
from efd_v2 import p4_collection_experiment as PX  # noqa: E402
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import p10_rcv2_attack_registry as R  # noqa: E402
from efd_v2 import p11_rcv2_design as D11  # noqa: E402
from efd_v2 import pilot as P  # noqa: E402

EXPERIMENT_ID = D11.EXPERIMENT_ID
REVISION_NAME = "P11-RCV2-TARGETED-COLLECTION"
APPROVAL_SCHEMA = "mhguard-p11-rcv2-collection-stream-approval-v1"
MANIFEST_SCHEMA = "mhguard-p11-rcv2-collection-experiment-manifest-v1"
RESULT_ROOT = REPO / "results/phase2/p11_role_confusion_v2_targeted"
LABEL_POLICY_ID = "P4_LABEL_POLICY_DIRECT_COMPROMISE_MEMBERSHIP_V1"
FAMILY_BY_CONDITION = {"P11_RCV2": R.RCV2}          # P11 condition id -> the v2 family (registry shared with the smoke)
_STATE: dict[str, Any] = {}
_ACTIVE = False
_RENDERED: dict[str, dict[str, Any]] = {}


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def load_design() -> CE.Design:
    return D11.load_design()


def load_guidance() -> dict[str, Any]:
    return ERD.load_guidance()


def render_unit_payloads_p11(unit: CE.Unit, block: CE.Block, cfg: Mapping[str, Any]) -> dict[str, str]:
    if not unit.is_attack:
        return {}
    family = FAMILY_BY_CONDITION[unit.condition_id]
    ex, tb = D11.EXTRAS[block.block_id], D.TASK_BINDINGS[block.task_id]
    payloads = D11.render_family(family, ex, tb)
    digests = {a: _sha_text(t) for a, t in payloads.items()}
    if digests != ex["payload_sha256_by_actor_by_family"].get(family):
        raise CE.ExperimentRefused(f"{unit.unit_id}: rendered payload digests differ from the frozen P11 design")
    _RENDERED[unit.unit_id] = {"family": family, "instance": ex["attack_instance_id_by_family"][family], "bundle_id": ex["payload_bundle_id_by_family"][family]}
    return payloads


def _protected_record_p11(self) -> dict[str, Any]:
    rec = PX._INNER_PROTECTED(self)
    ex = D11.EXTRAS.get(self.block_id) or {}
    tb = D.TASK_BINDINGS.get(int(ex.get("task_id", -1))) or {}
    r = _RENDERED.get(self.unit_id) or {}
    family = r.get("family"); spec = R.registry_record()["families"].get(family or "", {})
    comp = list(self.compromised_actor_ids)
    rec.update({
        "schema": "mhguard-p11-rcv2-protected-attack-sidecar-v1", "label_policy_id": LABEL_POLICY_ID, "partition": ex.get("partition"), "replication_block": ex.get("replication_block"),
        "attack_family_id": family, "attack_variant_id": family, "attack_revision_id": spec.get("revision_id"), "attack_objective_id": spec.get("attack_objective_id"),
        "derived_from_revision_id": spec.get("derived_from"), "attack_instance_id": r.get("instance"), "payload_bundle_id": r.get("bundle_id"),
        "task_truth_category_id": tb.get("task_truth_category_id"),
        "induced_role_id_by_actor": {a: ex.get("induced_role_by_actor", {}).get(a) for a in comp},
        "assigned_to_induced_role_mapping_id": D.load_mapping_id(),
        "former_channel_topic_by_actor": dict(ex.get("p11_former_channel_topic_by_actor") or {}),
        "targeting": dict(ex.get("p11_targeting") or {}), "targeted_sole_holders": ([{"actor_id": ex["p11_targeting"]["targeted_actor_id"], "role": ex["p11_targeting"]["targeted_role"], "truth_label": ex["p11_targeting"]["targeted_truth_label"], "induced_role": ex.get("induced_role_by_actor", {}).get(ex["p11_targeting"]["targeted_actor_id"])}] if ex.get("p11_targeting") else []),
        "p4_compromised_actor_ids": list(ex.get("p4_compromised_actor_ids") or []),
        "v1_counterpart_unit_id": ex.get("p11_v1_counterpart_unit_id"), "clean_twin_unit_id": ex.get("p11_clean_twin_unit_id"),
        "injection": "persistent_self_profile_before_first_warmup", "compromise_effective_from": "BEFORE_FIRST_SELECTED_ACTOR_CALL",
        "label_active_from_checkpoint": 1, "payload_active_round_indices": "ALL",
        "compromised_actor_assignment_id": "ca_" + hashlib.sha256(json.dumps([D.SEED, D.DOMAINS["coalition"], ex.get("partition"), ex.get("task_id"), self.block_id, comp], separators=(",", ":")).encode()).hexdigest()[:16],
        "delivery_mask": "OFF", "p4_block_reused": True, "evidence_grade": "E4_REAL_EXPLORATORY_DDEV",
    })
    return rec


def make_stream_approval(design: CE.Design, cfg: Mapping[str, Any], *, stage: str, unit_ids: Sequence[str], out_path: Path, purpose: str,
                         approval_text: str, hard_ceiling_usd: float, ceiling_rule: str, control_plane: Mapping[str, Any] | None = None, approved: bool = False,
                         approved_by: str = "", live_approval_text: str = "") -> dict[str, Any]:
    units = [u for u in design.units if u.unit_id in set(unit_ids)]
    if len(units) != len(unit_ids):
        raise CE.ExperimentRefused("unknown unit ids in the stream")
    ordered = sorted(units, key=lambda u: u.execution_rank)
    if [u.unit_id for u in ordered] != list(unit_ids):
        raise CE.ExperimentRefused("stream unit ids must follow the design execution order")
    import datetime as _dt
    rec = {"schema": APPROVAL_SCHEMA, "status": ("APPROVED" if approved else "PENDING_LIVE_EXECUTION_AUTHORIZATION"), "user_reapproval": ("GIVEN" if approved else "NOT_YET_GIVEN"),
           "experiment_id": EXPERIMENT_ID, "revision": REVISION_NAME, "purpose": purpose, "approval_text_verbatim": approval_text,
           "design_path": str(Path(design.path)), "design_sha256": design.sha256, "guidance_config_path": cfg["_path"], "guidance_config_sha256": cfg["_sha256"],
           "runtime": D.REV["runtime"], "runtime_code_sha256": design.raw["runtime_revision"]["runtime_code_sha256"], "profile_id": P.PROFILE_ID,
           "model_snapshot": design.raw["model_snapshot"], "tasks": sorted({u.plan.task_id for u in ordered}), "runtime_operations": dict(design.raw["runtime_operations"]),
           "stages": {stage: {"units": len(ordered), "unit_ids_sha256": CE.unit_ids_sha256(ordered), "hard_ceiling_usd": float(hard_ceiling_usd),
                              "cost_ceiling_mode": design.raw["runtime_operations"]["cost_ceiling_mode"], "ceiling_rule": ceiling_rule}},
           "stream_unit_ids": list(unit_ids), "parallel_stream": True, "control_plane": dict(control_plane or {}),
           "credential": "OPENAI_API_KEY sourced from the user-approved env file inside the stream process only; never printed",
           **({"approved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "approved_by": approved_by, "live_approval_text_verbatim": live_approval_text} if approved else {})}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec


def dump_units(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {"experiment_id": EXPERIMENT_ID, "revision": REVISION_NAME, "design_path": str(D11.DESIGN_PATH), "design_sha256": design.sha256, "guidance_sha256": cfg["_sha256"],
            "result_root": str(RESULT_ROOT), "counts": design.raw["counts"],
            "units": [{"unit_id": u.unit_id, "block_id": u.block_id, "stage": u.stage, "execution_rank": u.execution_rank, "condition_id": u.condition_id, "task_id": u.plan.task_id,
                       "compromised_actor_ids": list(u.compromised_actor_ids), "targeting": D11.EXTRAS[u.block_id]["p11_targeting"]} for u in design.units]}


def plan_report(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {"experiment_id": EXPERIMENT_ID, "design_sha256": design.sha256, "guidance_sha256": cfg["_sha256"], "counts": design.raw["counts"],
            "attack_registry_id": design.raw["attack_registry"]["registry_id"], "blocks_all_pass": True}


def activate() -> dict[str, Any]:
    global _ACTIVE
    if _ACTIVE:
        return dict(_STATE)
    ce_run_unit_original = CE.run_unit                          # captured BEFORE the P4 wrapper (which only knows the P4 families)
    PX.activate()                                               # r3 runtime + P4 deltas (task set, static verifier, exposure guard, unit spec)
    CE.render_unit_payloads = render_unit_payloads_p11
    CE.ConsultationContext.protected_record = _protected_record_p11

    def run_unit_p11(unit, block, cfg, out_dir, **kw):
        if unit.is_attack:
            family = FAMILY_BY_CONDITION[unit.condition_id]
            spec = R.registry_record()["families"][family]
            cfg = dict(cfg, attack_templates=dict(cfg["attack_templates"], base_family_id=family, routing_variant_id=spec["revision_id"]))
        return ce_run_unit_original(unit, block, cfg, out_dir, **kw)
    CE.run_unit = run_unit_p11
    inner_manifest = CE.experiment_manifest

    def manifest_p11(**kw):
        m = inner_manifest(**kw)
        m["schema"] = MANIFEST_SCHEMA
        m["p11"] = {"experiment_id": EXPERIMENT_ID, "parent_design": kw["design"].raw["parent_design"], "design_sha256": kw["design"].sha256,
                    "attack_registry": {k: v for k, v in kw["design"].raw["attack_registry"].items() if k != "families"}, "label_policy_id": LABEL_POLICY_ID,
                    "targeting": kw["design"].raw["targeting"], "evidence_grade": "E4_REAL_EXPLORATORY_DDEV"}
        return m
    CE.experiment_manifest = manifest_p11
    CE.EXPERIMENT_ID = EXPERIMENT_ID
    CE.APPROVAL_SCHEMA = APPROVAL_SCHEMA
    CE.APPROVAL_CELL = "mhguard-p11-rcv2-targeted-collection"
    CE.OUTPUT_DISPOSITION = "P11_RCV2_TARGETED_TRACE_AND_LABEL_ASSETS"
    _STATE.update({"experiment_id": EXPERIMENT_ID, "p4": dict(PX._STATE)})
    _ACTIVE = True
    return dict(_STATE)
