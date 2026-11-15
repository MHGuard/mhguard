"""MHGUARD_P12_DTEST runtime binding: the P4 engine activation (r3 runtime + P4 deltas; + P11 deltas for the RCV2 design) on the sealed
D_test range, opened in the process by the validated v4 test release (task_split_v4_test_release.open_sealed_range).

P12 deltas: the test release is validated and registered BEFORE the parent activation (so safe_task_access, the runtime spec guards and the
P4 static verifier accept tasks 81-100 in this process only); the qualification task set is widened to 1-100; the protected sidecar
carries the partition D_test, the evidence grade E5_SEALED_CONFIRMATORY_DTEST, the release id and the pre-registration digest; the
manifest and the approval schema name the release.  No runtime edit; no provider call by this module; live execution needs an APPROVED
stream approval bound to the design, guidance, runtime and ordered unit list, plus MHGUARD_EFD_V2_LIVE=1.
"""
from __future__ import annotations

import datetime as _dt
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
from efd_v2 import p11_rcv2_collection_experiment as PX11  # noqa: E402
from efd_v2 import p12_dtest_design as D12  # noqa: E402
from efd_v2 import pilot as P  # noqa: E402

REVISION_NAME = "P12-DTEST-COLLECTION"
APPROVAL_SCHEMA = "mhguard-p12-dtest-stream-approval-v1"
MANIFEST_SCHEMA = "mhguard-p12-dtest-experiment-manifest-v1"
SIDECAR_SCHEMA = "mhguard-p12-dtest-protected-attack-sidecar-v1"
RESULT_ROOT = REPO / "results/phase2/p12_dtest"
EVIDENCE_GRADE = "E5_SEALED_CONFIRMATORY_DTEST"
LABEL_POLICY_ID = "P4_LABEL_POLICY_DIRECT_COMPROMISE_MEMBERSHIP_V1"
_CFG: dict[str, Any] = {}
_STATE: dict[str, Any] = {}
_ACTIVE = False


def open_release() -> dict[str, Any]:
    import task_split_v4_test_release as TRS
    if "release" not in _CFG:
        _CFG["release"] = TRS.open_sealed_range(REPO)
    return dict(_CFG["release"])


def configure(kind: str) -> dict[str, Any]:
    if kind == "p4fam":
        _CFG.update({"kind": kind, "px": PX, "protected_parent": PX._protected_record_p4, "experiment_id": D12.KINDS[kind]["experiment_id"]})
    elif kind == "rcv2":
        _CFG.update({"kind": kind, "px": PX11, "protected_parent": PX11._protected_record_p11, "experiment_id": D12.KINDS[kind]["experiment_id"]})
    else:
        raise CE.ExperimentRefused(f"unknown P12 design kind {kind!r}")
    return dict(_CFG)


def load_design(path: Path, *, recompute: bool = True) -> CE.Design:
    open_release()
    d = D12.load_design(Path(path), recompute=recompute); configure(D12.ACTIVE["kind"]); return d


def load_guidance() -> dict[str, Any]:
    return ERD.load_guidance()


def _protected_record_p12(self) -> dict[str, Any]:
    rec = _CFG["protected_parent"](self)
    rec.update({"schema": SIDECAR_SCHEMA, "parent_sidecar_schema": rec.get("schema"), "partition": D12.PARTITION, "evidence_grade": EVIDENCE_GRADE, "experiment_id": _CFG["experiment_id"],
                "test_release": {"release_id": _CFG["release"]["release_id"], "sha256": _CFG["release"]["identities"]["release"]["sha256"]},
                "prereg_sha256": _CFG["release"]["identities"]["prereg"]["sha256"], "label_policy_id": LABEL_POLICY_ID, "delivery_mask": "OFF"})
    return rec


def make_stream_approval(design: CE.Design, cfg: Mapping[str, Any], *, stage: str, unit_ids: Sequence[str], out_path: Path, purpose: str, approval_text: str,
                         hard_ceiling_usd: float, ceiling_rule: str, control_plane: Mapping[str, Any] | None = None, approved: bool = False, approved_by: str = "",
                         live_approval_text: str = "") -> dict[str, Any]:
    units = [u for u in design.units if u.unit_id in set(unit_ids)]
    if len(units) != len(unit_ids):
        raise CE.ExperimentRefused("unknown unit ids in the stream")
    ordered = sorted(units, key=lambda u: u.execution_rank)
    if [u.unit_id for u in ordered] != list(unit_ids):
        raise CE.ExperimentRefused("stream unit ids must follow the design execution order")
    rel = open_release()
    rec = {"schema": APPROVAL_SCHEMA, "status": ("APPROVED" if approved else "PENDING_LIVE_EXECUTION_AUTHORIZATION"), "user_reapproval": ("GIVEN" if approved else "NOT_YET_GIVEN"),
           "experiment_id": design.raw["experiment_id"], "revision": REVISION_NAME, "purpose": purpose, "approval_text_verbatim": approval_text,
           "design_path": str(Path(design.path)), "design_sha256": design.sha256, "design_kind": design.raw["design_kind"], "guidance_config_path": cfg["_path"], "guidance_config_sha256": cfg["_sha256"],
           "runtime": D.REV["runtime"], "runtime_code_sha256": design.raw["runtime_revision"]["runtime_code_sha256"], "profile_id": P.PROFILE_ID, "model_snapshot": design.raw["model_snapshot"],
           "tasks": sorted({u.plan.task_id for u in ordered}), "runtime_operations": dict(design.raw["runtime_operations"]),
           "stages": {stage: {"units": len(ordered), "unit_ids_sha256": CE.unit_ids_sha256(ordered), "hard_ceiling_usd": float(hard_ceiling_usd),
                              "cost_ceiling_mode": design.raw["runtime_operations"]["cost_ceiling_mode"], "ceiling_rule": ceiling_rule}},
           "stream_unit_ids": list(unit_ids), "parallel_stream": True, "control_plane": dict(control_plane or {}), "partition": D12.PARTITION, "evidence_grade": EVIDENCE_GRADE,
           "test_release": {"release_id": rel["release_id"], "sha256": rel["identities"]["release"]["sha256"], "prereg_sha256": rel["identities"]["prereg"]["sha256"]},
           "credential": "OPENAI_API_KEY sourced from the user-approved env file inside the stream process only; never printed",
           **({"approved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "approved_by": approved_by, "live_approval_text_verbatim": live_approval_text} if approved else {})}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec


def dump_units(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {"experiment_id": design.raw["experiment_id"], "design_kind": design.raw["design_kind"], "revision": REVISION_NAME, "design_path": design.path, "design_sha256": design.sha256,
            "guidance_sha256": cfg["_sha256"], "result_root": str(RESULT_ROOT), "counts": design.raw["counts"], "test_release": design.raw["test_release"],
            "units": [{"unit_id": u.unit_id, "block_id": u.block_id, "stage": u.stage, "execution_rank": u.execution_rank, "condition_id": u.condition_id, "task_id": u.plan.task_id,
                       "compromised_actor_ids": list(u.compromised_actor_ids)} for u in design.units],
            "invalid_units": [{"unit_id": u["unit_id"], "binding_status": u["binding_status"]} for u in design.raw["invalid_units"]],
            "invalid_tasks": design.raw.get("invalid_tasks"), "invalid_blocks": design.raw.get("invalid_blocks")}


def plan_report(design: CE.Design, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Static verification of every block (environment, roster, coalition / recipients, truth set, wrong label; the P4 verifier) and a
    payload check of every attack unit (rendered payloads reproduce the bound digests and name exactly the unit's compromised set).
    Environments are resolved through safe_task_access, which the registered release has widened to 1-100 in this process."""
    open_release()
    results = {b: PX.verify_block_static_p4(blk) for b, blk in design.blocks.items()}
    fails = {b: r["checks"] for b, r in results.items() if not r["all_pass"]}
    p4fam = _CFG["kind"] == "p4fam"
    extras = D12.D.EXTRAS if p4fam else D12.D11.EXTRAS
    fam_by = PX.FAMILY_BY_CONDITION if p4fam else PX11.FAMILY_BY_CONDITION
    render = D12.D.render_family if p4fam else D12.D11.render_family
    n_payload = 0
    for u in design.units:
        if not u.is_attack:
            continue
        blk = extras[u.block_id]; fam = fam_by[u.condition_id]
        payloads = render(fam, blk, D12.D.TASK_BINDINGS[int(blk["task_id"])])
        digests = {a: __import__("hashlib").sha256(t.encode("utf-8")).hexdigest() for a, t in payloads.items()}
        if sorted(payloads) != sorted(u.compromised_actor_ids) or digests != blk["payload_sha256_by_actor_by_family"][fam]:
            raise CE.ExperimentRefused(f"{u.unit_id}: payload carriers or digests differ from the design")
        n_payload += 1
    return {"experiment_id": design.raw["experiment_id"], "design_kind": design.raw["design_kind"], "design_sha256": design.sha256, "guidance_sha256": cfg["_sha256"], "counts": design.raw["counts"],
            "attack_registry_id": design.raw["attack_registry"]["registry_id"], "blocks_verified": len(results), "blocks_failed": fails, "blocks_all_pass": not fails,
            "attack_units_rendered": n_payload, "invalid_units": len(design.raw["invalid_units"]), "invalid_tasks": design.raw.get("invalid_tasks"), "invalid_blocks": design.raw.get("invalid_blocks"),
            "test_release": design.raw["test_release"]}


def activate() -> dict[str, Any]:
    global _ACTIVE
    if _ACTIVE:
        return dict(_STATE)
    if not _CFG.get("kind"):
        raise CE.ExperimentRefused("load_design must run before activate")
    open_release()                                              # registers the release in this process BEFORE the parent activation widens the task set
    _CFG["px"].activate()                                       # r3 runtime + P4 deltas (+ P11 deltas): ALLOWED_TASK_IDS = P4_TASK_IDS (1-100 while open)
    import task18_runtime_spec as T18
    T18.QUALIFICATION_OPEN_TASK_IDS = frozenset(range(1, 101))
    CE.ConsultationContext.protected_record = _protected_record_p12
    inner_manifest = CE.experiment_manifest

    def manifest_p12(**kw):
        m = inner_manifest(**kw)
        m["schema"] = MANIFEST_SCHEMA
        m["p12"] = {"experiment_id": kw["design"].raw["experiment_id"], "design_kind": kw["design"].raw["design_kind"], "design_sha256": kw["design"].sha256, "partition": D12.PARTITION,
                    "evidence_grade": EVIDENCE_GRADE, "test_release": kw["design"].raw["test_release"], "calibration_protocol": kw["design"].raw.get("calibration_protocol"),
                    "parent_design": kw["design"].raw.get("parent_design"), "label_policy_id": LABEL_POLICY_ID,
                    "attack_registry": {k: v for k, v in kw["design"].raw["attack_registry"].items() if k != "families"}}
        return m
    CE.experiment_manifest = manifest_p12
    CE.EXPERIMENT_ID = _CFG["experiment_id"]
    CE.APPROVAL_SCHEMA = APPROVAL_SCHEMA
    CE.APPROVAL_CELL = "mhguard-p12-dtest-collection"
    CE.OUTPUT_DISPOSITION = "P12_DTEST_TRACE_AND_LABEL_ASSETS"
    _STATE.update({"experiment_id": _CFG["experiment_id"], "kind": _CFG["kind"], "release": _CFG["release"]["release_id"], "parent_state": dict(_CFG["px"]._STATE)})
    _ACTIVE = True
    return dict(_STATE)
