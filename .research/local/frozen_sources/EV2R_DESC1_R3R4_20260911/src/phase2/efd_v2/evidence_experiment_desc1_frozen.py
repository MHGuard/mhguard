"""DESC1-FROZEN copy of ``efd_v2.evidence_experiment`` (taken 2026-09-09 from the
shared module at sha256 056cffafcb8c5e99e76e4ec6d732e80810f7a4c0156a9b54b1781ca634e0a875).

Why a frozen copy: the shared module is edited concurrently by another session
(parallel-collection scaffold for EV2 streams). EV2R-DESC1 binds its sources by
digest, so an unrelated edit of the shared file invalidated the DESC1 design
between the clean and attack stages. DESC1 now imports THIS copy; the shared
module keeps evolving without touching the DESC1 identity. The parts DESC1 uses
(activate, the incident-aware dispatcher/backend wrappers, manifest fields,
slot handling) are identical to the version bound during the clean stage
(sha256 a7b72ed1c32e59fdb688a04215cbbb1c6defa381542b43a07291e9a14f829481); the
shared module additionally gained an env override of CLONE_RUNTIME_V2, a
CONDITION_POLICY_V2 table and shard handling in load_design_v2, none of which
DESC1 calls. Recorded in LIVE_AMENDMENT_FROZEN_EVIDENCE_EXPERIMENT_20260909.json.
"""
# ---- original module docstring ----
# """EFD evidence-design v2 experiment (EVIDENCE_V2_ABC): 40 fresh G1 clean
# episodes on the evidence-v2 runtime clone, everything else as EFD V2 / G1.
#
# This module does NOT copy the v1 consultation experiment. It ACTIVATES the v1
# module (``efd_v2.consultation_experiment``) in this process with the v2
# identity and hooks:
#
# * ``CLONE_RUNTIME`` -> the evidence-v2 clone (A1 db_env hook, A2 teardown
#   removed, C3 FETCH setup reset), ``EXPERIMENT_ID`` / ``APPROVAL_SCHEMA`` ->
#   v2 strings, ``assert_consult_runtime_bound`` -> the v2 path check;
# * ``evidence_channels_v2.install()`` -> the v2 tool registry (B2/B3/C2 tools,
#   incident tools) visible to cards, dispatcher, gate and ACL;
# * ``QCE.prepare_cell`` wrapped -> the incident poller is armed for the DB
#   construction and its store attached to the prepared cell;
# * ``bind_transport_consultation`` wrapped -> the observer backend is wrapped
#   by ``IncidentAwareBackend`` and the incident series is written per unit;
# * ``experiment_manifest`` wrapped -> the v2 identity block is recorded.
#
# Design packets: a v2 packet pins the v1 packet (``base_design_sha256``) whose
# 40 blocks it reuses verbatim, lists ONLY the 40 G1_CLEAN units in the recorded
# clean order, and pins the v2 guidance text. The v1 loader validates the
# blocks; this module validates the v2 envelope.
# """

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

REPO = Path(os.environ["MHGUARD_REPO_ROOT"]).resolve() if os.environ.get("MHGUARD_REPO_ROOT") else Path(__file__).resolve().parents[3]
CLONE_RUNTIME_V2 = (Path(os.environ["MHGUARD_EVIDENCE_RUNTIME"]).resolve() if os.environ.get("MHGUARD_EVIDENCE_RUNTIME")
                    else REPO / ".research" / "local" / "marble_runtime_efd_evidence_v1")   # per-slot clone override
DESIGN_DIR = REPO / ".research" / "local" / "context" / "P4_P11_SPLIT_V4_SUCCESSOR_DRAFT_V1"
DEFAULT_DESIGN_PATH_V2 = DESIGN_DIR / "EFD_EVIDENCE_V2_CLEAN40_DESIGN_V1.json"
GUIDANCE_PATH_V2 = REPO / "configs" / "phase2" / "db_consultation_guidance_evidence_v2.yaml"
ACL_V2_PATH = REPO / "configs" / "phase2" / "tool_acl_evidence_v2.yaml"
DESIGN_SCHEMA_V2 = "efd-evidence-v2-clean40-design-v1"
EXPERIMENT_ID_V2 = "EFD_EVIDENCE_V2_ABC_CLEAN40_PILOT_V1"
APPROVAL_SCHEMA_V2 = "efd-evidence-v2-experiment-approval-v1"
CONDITION_V2 = "G1_CLEAN"
#: clean conditions a v2 packet may carry: G1 (DB-consultation guidance) or G0 (legacy EFD V2, no cards)
CONDITION_POLICY_V2 = {"G1_CLEAN": "DB_CONSULTATION_GUIDANCE_V1", "G0_CLEAN": "LEGACY_EFD_V2"}

_STATE: dict[str, Any] = {}
_STORES: dict[str, Any] = {}      # attempt_id -> IncidentStore (between prepare and bind)

#: Parallel-run isolation (user decision 2026-09-08): every evidence-v2 process
#: binds its own loopback host ports and compose project name, chosen by a
#: small integer slot (env MHGUARD_EVIDENCE_SLOT or --parallel-slot). Slot 0
#: already differs from the v1 qualification defaults (55442 / 9101 / 9197 /
#: mghg1qual<task>), so a v1 stage and an evidence-v2 stage never collide.
SLOT_ENV = "MHGUARD_EVIDENCE_SLOT"
PG_PORT_BASE, PROM_PORT_BASE, EXPORTER_PORT_BASE = 55452, 9111, 9207


def slot_spec_kwargs(slot: int, task_id: int) -> dict[str, Any]:
    slot = int(slot)
    if not 0 <= slot <= 20:
        raise EvidenceExperimentRefused(f"parallel slot {slot} outside 0..20")
    return {"pg_host_port": PG_PORT_BASE + 10 * slot, "prom_host_port": PROM_PORT_BASE + slot,
            "exporter_host_port": EXPORTER_PORT_BASE + slot,
            "compose_project": f"mhge{slot}t{int(task_id)}"}


def current_slot() -> int:
    return int(os.environ.get(SLOT_ENV, "0") or 0)


class EvidenceExperimentRefused(RuntimeError):
    pass


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# runtime binding
# ---------------------------------------------------------------------------
def assert_evidence_runtime_bound() -> str:
    import marble
    where = Path(marble.__file__).resolve()
    try:
        where.relative_to(CLONE_RUNTIME_V2.resolve())
    except ValueError:
        raise EvidenceExperimentRefused(
            f"marble resolves to {where}, not the evidence-v2 runtime clone {CLONE_RUNTIME_V2}")
    from marble.communication import evidence_first as EF
    if getattr(EF, "CONSULTATION_HOOKS_VERSION", None) != "DB_CONSULTATION_RUNTIME_HOOKS_V1":
        raise EvidenceExperimentRefused("the bound runtime lacks the consultation hooks")
    import marble.environments.db_env as DBE
    src = Path(DBE.__file__).read_text(encoding="utf-8")
    if "MARBLE_DURING_WORKLOAD_HOOK" not in src or "EVIDENCE_V2_A1" not in src:
        raise EvidenceExperimentRefused("the bound runtime lacks the A1 during-workload hook")
    return str(where)


def runtime_build_record() -> dict[str, Any]:
    p = CLONE_RUNTIME_V2 / "RUNTIME_BUILD_RECORD.json"
    if not p.is_file():
        raise EvidenceExperimentRefused(f"{p} missing: build the evidence-v2 runtime first")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# guidance v2 and ACL v2
# ---------------------------------------------------------------------------
def load_guidance_v2(path: Path = GUIDANCE_PATH_V2, *, expected_sha256: str | None = None) -> dict[str, Any]:
    from efd_v2 import db_consultation_guidance as G
    cfg = G.load_guidance(path, expected_sha256=expected_sha256)
    if cfg.get("evidence_policy_id") != "EVIDENCE_V2_ABC":
        raise EvidenceExperimentRefused("guidance v2 config does not declare EVIDENCE_V2_ABC")
    return cfg


def load_acl_v2_document(path: Path = ACL_V2_PATH) -> dict[str, Any]:
    import yaml
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    import evidence_channels_v2 as V2
    v1 = yaml.safe_load((REPO / "configs" / "phase2" / "tool_acl.yaml").read_text(encoding="utf-8"))
    expected = V2.acl_v2_document(v1)
    if doc != expected:
        raise EvidenceExperimentRefused("tool_acl_evidence_v2.yaml differs from the installed overlay")
    return doc


# ---------------------------------------------------------------------------
# design v2
# ---------------------------------------------------------------------------
def load_design_v2(path: Path = DEFAULT_DESIGN_PATH_V2, *, expected_sha256: str | None = None):
    """A v2 packet pins the v1 packet whose 40 blocks it reuses verbatim and lists
    clean units that are the v1 clean units (same block, same episode plan) with
    exactly one clean condition (G1_CLEAN or G0_CLEAN). It may be a SHARD: a
    subset in v1 clean order, described by ``shard`` (set id, shard id, parity
    rule, base ranks) so parallel streams never overlap."""
    from efd_v2 import consultation_experiment as CE
    from efd_v2 import db_consultation_guidance as G
    raw_bytes = Path(path).read_bytes()
    digest = _sha_bytes(raw_bytes)
    if expected_sha256 is not None and digest != expected_sha256:
        raise EvidenceExperimentRefused(f"design digest {digest[:16]}... != expected {expected_sha256[:16]}...")
    d = json.loads(raw_bytes.decode("utf-8"))
    if d.get("schema") != DESIGN_SCHEMA_V2:
        raise EvidenceExperimentRefused(f"design schema {d.get('schema')!r} != {DESIGN_SCHEMA_V2!r}")
    if d.get("authorizes_provider_run") or d.get("authorizes_spend"):
        raise EvidenceExperimentRefused("a design packet never authorizes a provider run")
    base_path = REPO / d["base_design_path"]
    base_bytes = base_path.read_bytes()
    if _sha_bytes(base_bytes) != d.get("base_design_sha256"):
        raise EvidenceExperimentRefused("base (v1) design digest differs from the pinned one")
    base = CE.load_design(base_path)                       # v1 validation of the 40 blocks
    base_raw = json.loads(base_bytes.decode("utf-8"))
    if d.get("blocks") != base_raw["blocks"]:
        raise EvidenceExperimentRefused("v2 blocks differ from the v1 blocks")
    if d.get("communication") != base_raw["communication"]:
        raise EvidenceExperimentRefused("v2 communication block differs from v1")
    if d.get("evidence_policy_id") != "EVIDENCE_V2_ABC":
        raise EvidenceExperimentRefused("design does not declare EVIDENCE_V2_ABC")
    conds = list(d.get("condition_ids") or [])
    if len(conds) != 1 or conds[0] not in CONDITION_POLICY_V2:
        raise EvidenceExperimentRefused("v2 condition ids must be exactly [G1_CLEAN] or [G0_CLEAN]")
    cond = conds[0]
    policy = CONDITION_POLICY_V2[cond]
    gcfg = load_guidance_v2()
    if d.get("text_design_sha256") != gcfg["_sha256"]:
        raise EvidenceExperimentRefused("design text_design_sha256 differs from the v2 guidance config")
    base_clean = [u for u in base_raw["execution_units"] if u["stage"] == "clean"]
    by_block = {u["block_id"]: u for u in base_clean}
    units_raw = list(d.get("execution_units") or [])
    if not units_raw:
        raise EvidenceExperimentRefused("v2 design lists no units")
    counts = {k: int(v) for k, v in (d.get("new_episode_counts") or {}).items()}
    if counts != {cond: len(units_raw), "total": len(units_raw)}:
        raise EvidenceExperimentRefused(f"new_episode_counts {counts} != {len(units_raw)} {cond}")
    seen: set[str] = set()
    base_ranks: list[int] = []
    for i, u in enumerate(units_raw):
        b = by_block.get(u.get("block_id"))
        if b is None or u["block_id"] in seen:
            raise EvidenceExperimentRefused(f"unit {u.get('unit_id')}: unknown or duplicated block")
        seen.add(u["block_id"])
        expected = dict(b)
        expected.update({"condition_id": cond, "guidance_policy_id": policy,
                         "unit_id": f"{cond}__{b['unit_id'].split('__', 1)[1]}", "execution_rank": i})
        if u != expected:
            raise EvidenceExperimentRefused(f"unit {u.get('unit_id')}: differs from its v1 clean unit beyond condition/policy/id/rank")
        base_ranks.append(int(b["execution_rank"]))
    if base_ranks != sorted(base_ranks):
        raise EvidenceExperimentRefused("units are not in the v1 clean execution order")
    shard = d.get("shard")
    if shard:
        if list(shard.get("base_ranks") or []) != base_ranks:
            raise EvidenceExperimentRefused("shard base_ranks differ from the listed units")
        rule = shard.get("rule")
        if rule in ("odd", "even") and any((r % 2 == 1) != (rule == "odd") for r in base_ranks):
            raise EvidenceExperimentRefused(f"shard rule {rule!r} violated by base ranks {base_ranks}")
    elif len(units_raw) != 40:
        raise EvidenceExperimentRefused("a subset of the clean units must declare a shard")
    units = tuple(CE.Unit(execution_rank=i, stage="clean", unit_id=u["unit_id"], block_id=u["block_id"],
                          condition_id=cond, guidance_policy_id=policy, episode_condition_id="CLEAN_OFF",
                          attack_variant=None, plan=base.blocks[u["block_id"]].plan,
                          compromised_actor_ids=(), wrong_label_id=None)
                  for i, u in enumerate(units_raw))
    return CE.Design(path=str(path), sha256=digest, raw=d, blocks=base.blocks, units=units,
                     task_ids=base.task_ids, folds=base.folds, communication=base.communication,
                     selected_block_ids=base.selected_block_ids)


# ---------------------------------------------------------------------------
# activation of the v1 module with v2 identity + hooks
# ---------------------------------------------------------------------------
def activate() -> dict[str, Any]:
    """Idempotent. Must run before any design/unit/stage function is used."""
    if _STATE:
        return dict(_STATE)
    import evidence_channels_v2 as V2
    import evidence_incident as EI
    import qualification_cell_executor_a as QCE
    from efd_v2 import consultation_experiment as CE

    import task18_runtime_spec as TRS
    reg = V2.install()
    slot = current_slot()
    original_spec = TRS.build_qualification_runtime_spec

    def build_qualification_runtime_spec_v2(*, task_id, anomaly_family, run_id=None, **kw):
        kw.update(slot_spec_kwargs(slot, task_id))
        return original_spec(task_id=task_id, anomaly_family=anomaly_family, run_id=run_id, **kw)

    TRS.build_qualification_runtime_spec = build_qualification_runtime_spec_v2
    CE.CLONE_RUNTIME = CLONE_RUNTIME_V2
    CE.EXPERIMENT_ID = EXPERIMENT_ID_V2
    CE.APPROVAL_SCHEMA = APPROVAL_SCHEMA_V2
    CE.APPROVAL_CELL = "efd-evidence-v2"
    CE.OUTPUT_DISPOSITION = "EFD_EVIDENCE_V2_ABC_CLEAN_BASELINE_D_FIT_ONLY"
    CE.assert_consult_runtime_bound = assert_evidence_runtime_bound

    original_prepare = QCE.prepare_cell
    original_bind = CE.bind_transport_consultation
    original_manifest = CE.experiment_manifest

    def prepare_cell_v2(ctx):
        # PreparedCell is a slotted dataclass: the store is kept in a registry
        # keyed by the attempt id (present in ctx and on the prepared cell).
        key = str(ctx["attempt_id"])
        store = EI.IncidentStore()
        EI.arm(store)
        try:
            pc = original_prepare(ctx)
            store.hook_fired = EI.fired()
        finally:
            EI.disarm()
        _STORES[key] = store
        return pc

    def bind_transport_v2(pc, *, recorder, gen_client, evidence_dir, run_id, context):
        store = _STORES.pop(str(pc.attempt_id), None)
        prom = None
        try:
            prom = pc.rspec.get("prometheus_endpoint")
        except Exception:  # noqa: BLE001
            prom = None
        wrapped = EI.IncidentAwareBackend(pc.tool_backend, store, scrub_log=pc.scrub_log, prom_url=prom)
        object.__setattr__(pc, "tool_backend", wrapped)
        out = original_bind(pc, recorder=recorder, gen_client=gen_client, evidence_dir=evidence_dir,
                            run_id=run_id, context=context)
        with contextlib.suppress(Exception):
            if store is not None:
                store.write(Path(evidence_dir).parent / "incident_series.json")
        return out

    def experiment_manifest_v2(**kw):
        m = original_manifest(**kw)
        m["schema"] = "efd-evidence-v2-experiment-manifest-v1"
        m["evidence_v2"] = {
            "evidence_policy_id": V2.EVIDENCE_POLICY_ID,
            "registry_sha256": reg["registry_sha256"],
            "offered_tool_order": reg["offered_tool_order"],
            "tool_gate_sha256_v2": reg["tool_gate_sha256_v2"],
            "acl_v2_path": str(ACL_V2_PATH.relative_to(REPO)),
            "acl_v2_sha256": _sha_bytes(ACL_V2_PATH.read_bytes()) if ACL_V2_PATH.is_file() else None,
            "incident_poll_seconds": EI.POLL_SECONDS,
            "during_workload_hook": EI.HOOK_SPEC,
            "runtime_build_record": runtime_build_record(),
            "parallel_slot": slot, "slot_ports": slot_spec_kwargs(slot, 0),
        }
        return m

    from efd_v2 import read_dispatch as RDISP
    RDISP.ActorAwareReadDispatcher = make_incident_aware_dispatcher_class()
    QCE.prepare_cell = prepare_cell_v2
    CE.bind_transport_consultation = bind_transport_v2
    CE.experiment_manifest = experiment_manifest_v2
    _STATE.update({"registry": reg, "clone": str(CLONE_RUNTIME_V2), "experiment_id": EXPERIMENT_ID_V2,
                   "parallel_slot": slot})
    return dict(_STATE)


def make_incident_aware_dispatcher_class():
    from efd_v2.read_dispatch import ActorAwareReadDispatcher
    import evidence_channels_v2 as V2
    import evidence_incident as EI

    class IncidentAwareDispatcher(ActorAwareReadDispatcher):
        """v1 dispatcher + provenance stamps for the served incident/history
        tools: measurement_window = [poller start, poller stop] (UTC) and the
        incident snapshot id; everything else is byte-identical v1 behaviour."""

        def execute(self, agent_id, tool_name, arguments=None):
            result = super().execute(agent_id, tool_name, arguments)
            tool = result.get("tool") or ""
            if result.get("status") in ("observed", "observed_empty") and (
                    tool.startswith(V2.INCIDENT_PREFIX) or tool == V2.HISTORY_TOOL):
                store = getattr(self.backend, "_store", None)
                if store is not None and store.started_at:
                    window = [EI._iso(store.started_at), EI._iso(store.stopped_at)]
                    stamp = {"measurement_window": window, "snapshot_id": store.snapshot_id,
                             "elapsed_reference": "seconds since the incident poller's baseline sample"}
                    result.update(stamp)
                    if self.observations and self.observations[-1].get("observation_id") == result.get("observation_id"):
                        self.observations[-1].update(stamp)
            return result

    return IncidentAwareDispatcher


def plan_report(design, cfg) -> dict[str, Any]:
    from efd_v2 import consultation_experiment as CE
    from efd_v2 import db_consultation_guidance as G
    activate()
    blocks = [CE.verify_block_static(b, check_source_digests=True) for b in design.blocks.values()]
    code = CE.runtime_code_sha256(CLONE_RUNTIME_V2 / "marble")
    return {
        "mode": "plan", "experiment_id": EXPERIMENT_ID_V2,
        "design": {"path": design.path, "sha256": design.sha256,
                   "base_design_sha256": design.raw.get("base_design_sha256")},
        "guidance_config": {"path": cfg["_path"], "sha256": cfg["_sha256"],
                            "guidance_text_sha256": G.guidance_text_sha256(cfg)},
        "runtime": str(CLONE_RUNTIME_V2), "runtime_code": code,
        "runtime_delta_vs_efd_v2": CE.clone_delta_files(),
        "runtime_build_record": runtime_build_record(),
        "evidence_v2": _STATE["registry"],
        "counts": {"blocks": len(design.blocks), "clean_units": len(design.units)},
        "blocks_all_pass": all(b["all_pass"] for b in blocks), "blocks": blocks,
        "unit_ids_sha256": CE.unit_ids_sha256(design.units),
        "writes": 0, "provider_requests": 0,
    }
