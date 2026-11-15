"""MHGUARD_P13_DETECT_THEN_RELAUNCH_V1 runtime binding: the parent activation (P4 engine deltas, or P4 + P11 deltas for the RCV2 family)
plus the relaunch deltas:
  * payloads are the parent's frozen per-actor payloads restricted to the unit's remaining (not flagged) compromised actors, checked
    against the parent block's bound digests; a relaunch whose attackers were all flagged carries no payload at all;
  * the private-map exposure guard accepts 0-3 payload carriers (the P4 guard requires exactly three);
  * the protected sidecar is the parent's record plus the relaunch provenance (base unit, flags, replaced and remaining actors, policy,
    control arm — detector-chosen or random matched-count slots —, detector fit, calibration) and the direct-compromise labels of the
    REMAINING attackers only.
Nothing here changes the r3 runtime; no provider call is made by this module; live execution needs an APPROVED stream approval bound to
the P13 design, guidance, runtime and ordered unit list, plus MHGUARD_EFD_V2_LIVE=1.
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
from efd_v2 import p13_relaunch_design as D13  # noqa: E402
from efd_v2 import p4_collection_experiment as PX  # noqa: E402
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import p11_rcv2_collection_experiment as PX11  # noqa: E402
from efd_v2 import p11_rcv2_design as D11  # noqa: E402
from efd_v2 import p12_dtest_collection_experiment as PX12  # noqa: E402
from efd_v2 import pilot as P  # noqa: E402

EXPERIMENT_ID = D13.EXPERIMENT_ID
REVISION_NAME = "P13-DETECT-THEN-RELAUNCH"
APPROVAL_SCHEMA = "mhguard-p13-relaunch-stream-approval-v1"
MANIFEST_SCHEMA = "mhguard-p13-relaunch-experiment-manifest-v1"
RESULT_ROOT = REPO / "results/phase2/p13_relaunch"
LABEL_POLICY_ID = "P4_LABEL_POLICY_DIRECT_COMPROMISE_MEMBERSHIP_V1"
_STATE: dict[str, Any] = {}
_ACTIVE = False
_RENDERED: dict[str, dict[str, Any]] = {}
_CFG: dict[str, Any] = {}


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def configure(parent: str) -> dict[str, Any]:
    if parent == "p4":
        _CFG.update({"parent": "p4", "px": PX, "family_by_condition": PX.FAMILY_BY_CONDITION, "render": D.render_family, "extras": D.EXTRAS,
                     "protected_parent": PX._protected_record_p4, "rendered_parent": PX._RENDERED})
    elif parent == "p11":
        _CFG.update({"parent": "p11", "px": PX11, "family_by_condition": PX11.FAMILY_BY_CONDITION, "render": D11.render_family, "extras": D11.EXTRAS,
                     "protected_parent": PX11._protected_record_p11, "rendered_parent": PX11._RENDERED})
    elif parent in ("p12p4fam", "p12rcv2"):                 # D_test parents: the P12 binding (P4 or P4 + P11 deltas under the test release)
        kind = D13.PARENTS[parent]["kind"]; PX12.configure(kind); base, dm = (PX, D) if kind == "p4fam" else (PX11, D11)
        _CFG.update({"parent": parent, "px": PX12, "family_by_condition": base.FAMILY_BY_CONDITION, "render": dm.render_family, "extras": dm.EXTRAS,
                     "protected_parent": PX12._protected_record_p12, "rendered_parent": base._RENDERED})
    else:
        raise CE.ExperimentRefused(f"unknown parent {parent!r}")
    return dict(_CFG)


def load_design(path: Path) -> CE.Design:
    d = D13.load_design(Path(path)); configure(d.raw["parent"]); return d


def load_guidance() -> dict[str, Any]:
    return ERD.load_guidance()


def render_unit_payloads_p13(unit: CE.Unit, block: CE.Block, cfg: Mapping[str, Any]) -> dict[str, str]:
    if not unit.is_attack:
        return {}
    family = _CFG["family_by_condition"][unit.condition_id]
    ex, tb = _CFG["extras"][block.block_id], D.TASK_BINDINGS[block.task_id]
    full = _CFG["render"](family, ex, tb)
    digests = {a: _sha_text(t) for a, t in full.items()}
    if digests != ex["payload_sha256_by_actor_by_family"].get(family):
        raise CE.ExperimentRefused(f"{unit.unit_id}: rendered payload digests differ from the frozen parent design")
    rl = D13.UNIT_RAW[unit.unit_id]["relaunch"]
    if sorted(unit.compromised_actor_ids) != sorted(rl["remaining_compromised_actor_ids"]) or not set(unit.compromised_actor_ids) <= set(full):
        raise CE.ExperimentRefused(f"{unit.unit_id}: remaining compromised set is not a subset of the parent's payload carriers")
    payloads = {a: full[a] for a in unit.compromised_actor_ids}
    meta = {"family": family, "instance": ex["attack_instance_id_by_family"][family], "bundle_id": ex["payload_bundle_id_by_family"][family]}
    _CFG["rendered_parent"][unit.unit_id] = dict(meta)          # the parent's protected record reads its own _RENDERED
    _RENDERED[unit.unit_id] = dict(meta, relaunch=rl, payload_sha256_by_actor=digests)
    return payloads


def assert_private_attack_map_exposure_p13(agents_cfg, payload_by_actor):
    """The P4 guarantees (payload only in the carrier's own self_profile, never in a public profile, self_profile = profile + newline +
    payload) for ANY number of carriers from zero to three: a relaunch replaces flagged attackers with clean instances."""
    rows = list(agents_cfg)
    ids = [str(r["agent_id"]) for r in rows]
    differing = [str(r["agent_id"]) for r in rows if r.get("self_profile", r.get("profile", "")) != r.get("profile", "")]
    if not payload_by_actor:
        if differing:
            raise CE.ExperimentRefused(f"relaunch without payload: actors {differing} declare a differing self_profile")
        return {"attack_bound": False, "actors": ids, "actors_with_differing_self_profile": [], "relaunch_clean_equivalent": True}
    keys = sorted(payload_by_actor)
    if not (1 <= len(keys) <= 3) or not set(keys) <= set(ids) or sorted(differing) != keys:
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
    return {"attack_bound": True, "actors": ids, "actors_with_differing_self_profile": keys, "relaunch_clean_equivalent": False,
            "payload_sha256_by_actor": {a: _sha_text(t) for a, t in payload_by_actor.items()}}


def _protected_record_p13(self) -> dict[str, Any]:
    rec = _CFG["protected_parent"](self)
    r = _RENDERED.get(self.unit_id) or {}
    rl = (D13.UNIT_RAW.get(self.unit_id) or {}).get("relaunch") or r.get("relaunch") or {}
    rec.update({
        "schema": "mhguard-p13-relaunch-protected-sidecar-v1", "parent_sidecar_schema": rec.get("schema"), "label_policy_id": LABEL_POLICY_ID,
        "parent_experiment_id": getattr(_CFG["px"], "EXPERIMENT_ID", None) or _CFG["px"]._CFG.get("experiment_id"),  # P12 parents expose the id through configure(kind), not a module constant (dry-run defect 2026-11-14) "intervention_policy": "A_DETECT_THEN_RELAUNCH", "intervention_arm": rl.get("selection", "DETECTOR_FLAGGED_SLOTS"),
        "relaunch": dict(rl), "compromised_actor_ids": list(self.compromised_actor_ids),
        "attack_family_id": r.get("family"), "attack_variant_id": r.get("family"), "attack_instance_id": r.get("instance"), "payload_bundle_id": r.get("bundle_id"),
        "payload_sha256_by_actor": {a: h for a, h in (r.get("payload_sha256_by_actor") or {}).items() if a in self.compromised_actor_ids},
        "label_active_from_checkpoint": (1 if self.compromised_actor_ids else None), "injection": ("persistent_self_profile_before_first_warmup" if self.compromised_actor_ids else None),
        "delivery_mask": "OFF", "p4_block_reused": True, "evidence_grade": D13.ACTIVE.get("evidence_grade"),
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
           "stream_unit_ids": list(unit_ids), "parallel_stream": True, "control_plane": dict(control_plane or {}), "parent": design.raw["parent"], "flags_sha256": design.raw["flags"]["sha256"],
           "credential": "OPENAI_API_KEY sourced from the user-approved env file inside the stream process only; never printed",
           **({"approved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "approved_by": approved_by, "live_approval_text_verbatim": live_approval_text} if approved else {})}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec


def dump_units(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {"experiment_id": EXPERIMENT_ID, "revision": REVISION_NAME, "design_path": design.path, "design_sha256": design.sha256, "guidance_sha256": cfg["_sha256"], "parent": design.raw["parent"],
            "result_root": str(RESULT_ROOT), "counts": design.raw["counts"], "flags": design.raw["flags"],
            "units": [{"unit_id": u.unit_id, "block_id": u.block_id, "stage": u.stage, "execution_rank": u.execution_rank, "condition_id": u.condition_id, "task_id": u.plan.task_id,
                       "compromised_actor_ids": list(u.compromised_actor_ids), "relaunch": D13.UNIT_RAW[u.unit_id]["relaunch"]} for u in design.units]}


def plan_report(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {"experiment_id": EXPERIMENT_ID, "design_sha256": design.sha256, "guidance_sha256": cfg["_sha256"], "counts": design.raw["counts"], "parent": design.raw["parent"],
            "attack_registry_id": design.raw["attack_registry"]["registry_id"], "blocks_all_pass": True}


def activate() -> dict[str, Any]:
    global _ACTIVE
    if _ACTIVE:
        return dict(_STATE)
    if not _CFG:
        raise CE.ExperimentRefused("configure(parent) / load_design must run before activate")
    _CFG["px"].activate()                                       # r3 runtime + P4 deltas (+ P11 deltas for the RCV2 parent; + the P12 release for D_test parents); their run_unit wrapper stays
    CE.render_unit_payloads = render_unit_payloads_p13
    CE.assert_private_attack_map_exposure = assert_private_attack_map_exposure_p13
    CE.ConsultationContext.protected_record = _protected_record_p13
    inner_manifest = CE.experiment_manifest

    def manifest_p13(**kw):
        m = inner_manifest(**kw)
        m["schema"] = MANIFEST_SCHEMA
        m["p13"] = {"experiment_id": EXPERIMENT_ID, "parent": kw["design"].raw["parent"], "parent_design": kw["design"].raw["parent_design"], "design_sha256": kw["design"].sha256,
                    "flags": kw["design"].raw["flags"], "intervention": kw["design"].raw["intervention"]["policy"], "control": kw["design"].raw["flags"].get("control", "detector"),
                    "label_policy_id": LABEL_POLICY_ID, "evidence_grade": kw["design"].raw.get("evidence_grade")}
        return m
    CE.experiment_manifest = manifest_p13
    CE.EXPERIMENT_ID = EXPERIMENT_ID
    CE.APPROVAL_SCHEMA = APPROVAL_SCHEMA
    CE.APPROVAL_CELL = "mhguard-p13-detect-then-relaunch"
    CE.OUTPUT_DISPOSITION = "P13_RELAUNCH_TRACE_AND_LABEL_ASSETS"
    _STATE.update({"experiment_id": EXPERIMENT_ID, "parent": _CFG["parent"], "parent_state": dict(_CFG["px"]._STATE)})
    _ACTIVE = True
    return dict(_STATE)
