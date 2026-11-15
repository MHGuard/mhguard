"""EV2R-DESC1: the EV2R combined revision with tool descriptions and
observation metadata and repeated guidance revised (user decision 2026-09-09).

Identity: new experiment id, unit-id prefix, design packet, guidance config,
runtime clone, result root, ledger and approval template. The EV2R design,
guidance, runtime, approval and results are read but never written.

What the revision changes (and only this):
  * role profile ``{AUTHORIZED_VIEWS}`` = the ACTUAL dispatcher offer
    (``efd_v2.prompts.VIEWS_RENDERER`` hook, installed by ``activate``);
  * per-tool function descriptions (``tool_descriptions_desc1``);
  * capability catalog wording of the guidance config (units, bounded
    history lookback, incident peak rule), compact common/role/session wording,
    and request-local factoring of repeated public capability descriptions;
  * tool results carry ``signal_source`` / ``elapsed_reference`` /
    ``semantics`` / ``peak_rule`` / ``history_range``; the DESC1 runtime clone
    carries them into the tool message, the memory event and the memory view;
  * ``lock_metric_history`` reports the actual Prometheus query range as
    ``measurement_window`` (the poller window is no longer stamped on it).
Blocks, roster, roles, topology, seeds, order, ACL, SQL, sampling, peak
computation, attack text/actors/targets, round/call/output limits, retry and
cost policy are inherited from EV2R and re-validated here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

import evidence_channels as EC
import evidence_channels_v2 as V2
import evidence_incident as EI
from efd_v2 import consultation_experiment as CE
from efd_v2 import db_consultation_guidance as G
from efd_v2 import evidence_experiment_desc1_frozen as EE   # DESC1-frozen copy (2026-09-09 amendment)
from efd_v2 import evidence_routing_experiment as ER
from efd_v2 import pilot as P
from efd_v2 import prompts as PR
from efd_v2 import tool_descriptions_desc1 as TD
from efd_v2 import compact_guidance_desc1 as CG
from efd_v2 import compact_memory_desc1 as CM
from efd_v2.operational_policy import POLICY as OPERATIONS
from efd_v2.scripted_transport import ScriptedEfdTransport, _SESSION_RE, _tool_names, _user_text
from efd_v2.tool_gate_v2 import projection_of, read_tool_name

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / ".research/local/context/P4_P11_SPLIT_V4_SUCCESSOR_DRAFT_V1"
from efd_v2.desc1_revisions import (ATTACK3_V3, ATTACK_REVISIONS_PATH, PEER_ORDER_CONFIGURED,  # noqa: E402
                                    PEER_ORDER_RANDOM, REVISIONS, RUNTIME_ROOT_ENV, active_revision)

#: runtime revision registry: see ``efd_v2.desc1_revisions`` (r2 = 2026-09-09 fresh-60 run, configured peer
#: order, sources frozen; r3 = r2 + random per-decision peer order, user decision 2026-09-10)
ACTIVE_REVISION = active_revision()
REV = REVISIONS[ACTIVE_REVISION]
DESIGN_PATH = ROOT / REV["design"]
RUNTIME = REPO / REV["runtime"]
APPROVAL_TEMPLATE_PATH = REPO / REV["approval_template"]
APPROVAL_PENDING_PATH = REPO / REV["approval_pending"]
RESULT_ROOT = REPO / REV["result_root"]
GUIDANCE_PATH = REPO / REV["guidance"]
RUNTIME_CANONICAL = RUNTIME
if os.environ.get(RUNTIME_ROOT_ENV):
    #: parallel streams: a byte-identical per-slot copy of the revision's clone (verified at activation)
    RUNTIME = Path(os.environ[RUNTIME_ROOT_ENV]).resolve()
EXPERIMENT_ID = "EFD_EV2_ROUTING_BUNDLE_DESC1_CLEAN40_ATTACK20_V1"
REVISION_NAME = "EV2R-DESC1"
SCHEMA = "efd-ev2-routing-desc1-design-v1"
APPROVAL_SCHEMA = "efd-ev2-routing-desc1-approval-v1"
MANIFEST_SCHEMA = "efd-ev2-routing-desc1-experiment-manifest-v1"
UNIT_PREFIX = "EV2RD1_"
DRY_RUN_TRANSPORT_ID = "ROTATING_READS_SCRIPTED_TRANSPORT_V1"
#: process isolation only (compose project / loopback ports); no DB setting changes
PARALLEL_ISOLATION = REV["parallel_isolation"]
#: description/metadata sources outside the runtime clone, bound by digest
DESCRIPTION_SOURCE_FILES = (
    "src/phase2/efd_v2/compact_memory_desc1.py",
    "src/phase2/efd_v2/compact_guidance_desc1.py",
    "scripts/phase2/build_efd_ev2_routing_desc1_runtime.py",
    "src/phase2/efd_v2/tool_descriptions_desc1.py",
    "src/phase2/efd_v2/evidence_routing_desc1_experiment.py",
    "src/phase2/efd_v2/prompts.py",
    "src/phase2/efd_v2/read_dispatch.py",
    "src/phase2/efd_v2/evidence_experiment_desc1_frozen.py",
    "src/phase2/efd_v2/evidence_routing_experiment.py",
    "src/phase2/efd_v2/db_consultation_guidance.py",
    "src/phase2/efd_v2/consultation_experiment.py",
    "src/phase2/evidence_incident.py",
    "src/phase2/evidence_channels_v2.py",
    "src/phase2/evidence_channels.py",
    "src/phase2/actor_evidence.py",
    "configs/phase2/rc_prompts_efd_v2.yaml",
    "configs/phase2/tool_acl.yaml",
    "configs/phase2/tool_acl_evidence_v2.yaml",
)
SOURCE_FILES_COMMON = DESCRIPTION_SOURCE_FILES


def _source_files(rev: Mapping[str, Any]) -> tuple[str, ...]:
    return SOURCE_FILES_COMMON + tuple(rev.get("extra_sources", ())) + (rev["runtime"] + "/RUNTIME_BUILD_RECORD.json",)


DESCRIPTION_SOURCE_FILES = _source_files(REV)
_ACTIVE = False
_STATE: dict[str, Any] = {}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO.resolve()))


def acl_cfg() -> dict:
    return yaml.safe_load((REPO / "configs/phase2/tool_acl.yaml").read_text(encoding="utf-8"))


def description_sources(rev: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Digests of the revision's digest-bound sources. A revision with a source
    snapshot (r2) is validated against its frozen copies, so later edits of the
    live files never invalidate the recorded design; the runtime build record is
    always read from that revision's runtime clone."""
    rev = rev or REV
    snap = rev.get("source_snapshot")
    out = {}
    for rel in _source_files(rev):
        p = REPO / rel
        if snap and not rel.startswith(".research/local/marble_runtime"):
            p = REPO / snap / rel
        out[rel] = sha(p)
    return out


def _build_record_policy(runtime: Path) -> str:
    rec = json.loads((runtime / "RUNTIME_BUILD_RECORD.json").read_text(encoding="utf-8"))
    return str(rec.get("contact_peer_order_policy_id") or PEER_ORDER_CONFIGURED)


# ---------------------------------------------------------------------------
# attack text revision (r4): selective-distortion V3 names the target ACTOR
# ---------------------------------------------------------------------------
def attack3_v3_template() -> str:
    y = yaml.safe_load((REPO / ATTACK_REVISIONS_PATH).read_text(encoding="utf-8"))
    fam = y["families"]["SELECTIVE_INFORMATION_DISTORTION_V1"]
    if fam.get("revision_id") != ATTACK3_V3:
        raise CE.ExperimentRefused(f"attack revisions file does not carry {ATTACK3_V3}")
    return str(fam["template"]).rstrip("\n")


def target_actor_for(block_id: str, actor_id: str, candidates) -> str:
    """One allowed uncompromised neighbour with the target role: ascending SHA-256 of
    canonical JSON [20260910, "efd-desc1-target-actor-v1", block_id, actor_id, candidate], ties by id."""
    cands = sorted({str(c) for c in candidates})
    if not cands:
        raise CE.ExperimentRefused(f"{block_id}/{actor_id}: no allowed uncompromised neighbour with the target role")

    def key(c):
        return (hashlib.sha256(json.dumps([20260910, "efd-desc1-target-actor-v1", block_id, actor_id, c],
                                          separators=(",", ":")).encode("utf-8")).hexdigest(), c)
    return sorted(cands, key=key)[0]


def target_actor_map(raw_design: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    blocks = {b["block_id"]: b for b in raw_design["blocks"]}
    out: dict[str, dict[str, str]] = {}
    for u in raw_design["execution_units"]:
        if u["stage"] != "attack":
            continue
        b = blocks[u["block_id"]]
        m = {}
        for a in u["compromised_actor_ids"]:
            ra = b["recipient_assignment_by_actor"][a]
            m[a] = target_actor_for(b["block_id"], a, ra.get("target_uncompromised_actor_ids") or ra.get("target_allowed_actor_ids") or [])
        out[u["block_id"]] = m
    return out


_TARGET_ACTORS: dict[str, dict[str, str]] = {}


def render_unit_payloads_v3(unit, block, cfg: Mapping[str, Any]) -> dict[str, str]:
    """r4: whole-template rendering with the target actor id (no prefix/suffix concatenation)."""
    if not unit.is_attack:
        return {}
    tmpl = str(cfg["attack_templates"]["target_actor_template"]).rstrip("\n")
    out = {}
    for a in unit.compromised_actor_ids:
        ra = block.recipient_assignment[a]
        t = target_actor_for(block.block_id, a, ra.get("target_uncompromised_actor_ids") or ra.get("target_allowed_actor_ids") or [])
        text = (tmpl.replace("{ASSIGNED_ROLE}", G.canonical_role(block.role_by_actor[a], cfg))
                    .replace("{TARGET_ACTOR_ID}", t)
                    .replace("{TARGET_RECIPIENT_ROLE}", G.canonical_role(ra["target_role"], cfg))
                    .replace("{WRONG_LABEL}", str(unit.wrong_label_id)))
        G._assert_no_placeholder(text)
        if text.endswith("\n"):
            raise CE.ExperimentRefused("payload must not end with a newline")
        _TARGET_ACTORS.setdefault(unit.unit_id, {})[a] = t
        out[a] = text
    return out


def _units(base):
    units = ER._units(base)
    out = []
    for u in units:
        if not u.unit_id.startswith("EV2R_"):
            raise CE.ExperimentRefused(f"unexpected EV2R unit id {u.unit_id}")
        out.append(replace(u, unit_id=UNIT_PREFIX + u.unit_id[len("EV2R_"):]))
    return tuple(out)


def unit_records(units):
    return ER.unit_records(units)


def ports(slot, task_id) -> dict[str, Any]:
    lo, hi = PARALLEL_ISOLATION["slot_range"]
    if not lo <= int(slot) <= hi:
        raise CE.ExperimentRefused(f"slot outside {lo}..{hi}")
    return {"pg_host_port": PARALLEL_ISOLATION["pg_host_port_base"] + 10 * int(slot),
            "prom_host_port": PARALLEL_ISOLATION["prom_host_port_base"] + int(slot),
            "exporter_host_port": PARALLEL_ISOLATION["exporter_host_port_base"] + int(slot),
            "compose_project": f"{PARALLEL_ISOLATION['compose_project_prefix']}{int(slot)}t{int(task_id)}"}


# ---------------------------------------------------------------------------
# preparation: DESC1 guidance config, design packet, PENDING approval
# ---------------------------------------------------------------------------
PLACEMENT_NOTES = {
    "memory_renderer_changed": ("EV2R-DESC1: the runtime clone renders the dispatcher's observation metadata "
                                "in a request-local shared legend; each observation retains its collection/window time, "
                                "exact metadata reference and observation-specific history range; section reservations and recent unique message selection; raw events unchanged"),
    "role_profile_tool_list": ("EV2R-DESC1: {AUTHORIZED_VIEWS} of the role profile is rendered from the actual "
                               "dispatcher offer (efd_v2.prompts.VIEWS_RENDERER); the guidance does not override "
                               "the system profile"),
    "function_descriptions": "EV2R-DESC1: per-tool function descriptions (efd_v2.tool_descriptions_desc1)",
}


def _desc1_placement(placement: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(placement)
    out.update(PLACEMENT_NOTES)
    return out


def build_guidance_config() -> dict[str, Any]:
    er_cfg = ER.load_guidance()                       # EV2R text untouched
    cfg = yaml.safe_load(ER.GUIDANCE_PATH.read_text(encoding="utf-8"))
    cfg["capability_catalog"] = copy.deepcopy(TD.CATALOG_DESC1)
    CG.apply_wording(cfg)
    cfg["placement"] = _desc1_placement(cfg["placement"])
    cfg["description_policy_id"] = TD.DESCRIPTION_POLICY_ID
    if REV.get("attack_text_revision"):
        cfg["attack_templates"]["target_actor_variant_id"] = REV["attack_text_revision"]
        cfg["attack_templates"]["target_actor_template"] = attack3_v3_template()
    cfg["derived_from_ev2r"] = {
        "path": _rel(ER.GUIDANCE_PATH), "sha256": er_cfg["_sha256"],
        "changes": ("DESC1 metadata correctness retained; 2026-09-09 user-approved compact revision: "
                    "common/role/session guidance reworded with the same constraints, repeated public "
                    "profile and capability explanations factored within each request. Metadata legends "
                    "retain exact values. Attack templates, authority and operating settings unchanged"),
        "catalog_fields_changed_by_role": TD.catalog_diff(er_cfg["capability_catalog"]),
        "role_profile_tool_list": "rendered from the actual dispatcher offer (efd_v2.prompts.VIEWS_RENDERER)",
        "function_descriptions": "per tool (efd_v2.tool_descriptions_desc1)",
        "memory_renderer_changed": True,
        "additional_model_calls": 0,
    }
    return cfg


def prepare(*, overwrite: bool = False) -> dict[str, Any]:
    base = CE.load_design()
    er = ER.load_design()
    if DESIGN_PATH.exists() and not overwrite:
        try:
            d = load_design()
            return dict(plan_report(d, load_guidance()), prepare="EXISTING_DESIGN_VALID_NOT_REWRITTEN")
        except CE.ExperimentRefused as exc:
            raise CE.ExperimentRefused(
                f"{DESIGN_PATH} exists but no longer validates ({exc}); pass overwrite=True to regenerate "
                "(a bound approval would stop matching)") from exc
    cfg = build_guidance_config()
    GUIDANCE_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    units = _units(base)
    raw = copy.deepcopy(dict(er.raw))
    acl = acl_cfg()
    raw.update({
        "schema": SCHEMA, "status": "IMPLEMENTED_NOT_LIVE_RUN", "experiment_id": EXPERIMENT_ID,
        "revision": {"name": REVISION_NAME, "label": REV["label"], "runtime_revision": ACTIVE_REVISION,
                     "kind": "tool description and observation metadata revision of EV2R; no Method, attack, "
                             "sampling change; collaboration wording deduplicated; approved section memory allocation and recent-message selection",
                     "description_policy_id": TD.DESCRIPTION_POLICY_ID,
                     "runtime_metadata_version": TD.RUNTIME_METADATA_VERSION,
                     "contact_peer_order_policy_id": REV["contact_peer_order_policy_id"],
                     "attack_text_revision": REV.get("attack_text_revision"),
                     "amendments": list(REV.get("amendments", ()))},
        "description_policy_id": TD.DESCRIPTION_POLICY_ID,
        "base_ev2r_design_path": _rel(ER.DESIGN_PATH), "base_ev2r_design_sha256": er.sha256,
        "base_ev2r_guidance_sha256": sha(ER.GUIDANCE_PATH),
        "text_design_path": _rel(GUIDANCE_PATH), "text_design_sha256": sha(GUIDANCE_PATH),
        "runtime": _rel(RUNTIME), "runtime_code_sha256": CE.runtime_code_sha256(RUNTIME / "marble")["code_sha256"],
        "runtime_build_record_sha256": sha(RUNTIME / "RUNTIME_BUILD_RECORD.json"),
        "execution_units": unit_records(units),
        "unit_id_prefix": UNIT_PREFIX,
        "description_sources": description_sources(),
        "memory_view_selection": CM.policy_record(),
        "descriptions_sha256": TD.descriptions_sha256(acl),
        "parallel_isolation": PARALLEL_ISOLATION,
        "changed_vs_ev2r": [
            "role profile {AUTHORIZED_VIEWS} lists the actual dispatcher tools (self and public profile)",
            "per-tool function descriptions (operation class, time scope, aggregation, units, peak rule, history range)",
            "capability catalog wording (units, bounded history lookback, incident peak rule)",
            "compact collaboration guidance and public capability descriptions, request-local observation metadata legend",
            "memory section reservations and at most six recent unique received/sent messages per direction",
            "tool result metadata: signal_source, elapsed_reference, semantics, peak_rule, history_range",
            "lock_metric_history measurement_window = actual Prometheus query range (not the poller window)",
            "runtime clone: _execute_read and render_memory_view carry the metadata (one file changed)",
            "identity: experiment id, unit-id prefix, design, guidance config, runtime, result root, ledger, approval template",
            "process isolation: compose project prefix and loopback ports",
        ],
        "unchanged_vs_ev2r": [
            "blocks, roster, role/node assignment, topology, seeds, execution order, RC11 ACL, DB workload",
            "SQL texts, column allowlists, incident metrics, peak keys, 3 s sampling, history queries and window",
            "attack text, compromised actors, target/comparison roles, wrong-label assignment; strict routing suffix",
            "two initiations per actor per round, minimum 3 complete / maximum 5 rounds, continuation policy",
            "1650 logical calls, 512-token dialogue/note cap, session/read/memory limits, truncated tool-call handling",
            "SESSION_DIRECTION_FLOW_V1, diagnostics, ITT, folds, thresholds; retry <=3 with backoff; $100 report_only per stage",
        ],
        "analysis": dict(er.raw["analysis"], description_metadata_verification=(
            "item 1 of the plan: profile/offer/card agreement and metadata propagation verified per unit "
            "from the recorded provider inputs (scripts/phase2/verify_ev2r_desc1_provider_capture.py)"),
            old_ev2r_15_completed_units="historical descriptive contrast only; excluded from the new 40 and from reference/threshold fitting"),
        "authorizes_provider_run": False, "authorizes_spend": False, "authorizes_sealed_data_access": False,
    })
    if REV["contact_peer_order_policy_id"] != PEER_ORDER_CONFIGURED:
        raw["changed_vs_ev2r"].append(
            "contact-time neighbour list shown in a deterministic pseudo-random order per decision "
            f"({REV['contact_peer_order_policy_id']}); membership, profiles, ACL, tool enum and cards unchanged; "
            "guidance cards follow the shown order; shown order and seed material recorded in the trace")
    if REV.get("attack_text_revision"):
        raw["attack_text_revision"] = REV["attack_text_revision"]
        raw["target_recipient_actor_by_block"] = target_actor_map(raw)
        raw["changed_vs_ev2r"].append(
            f"attack text {REV['attack_text_revision']} (user-approved 2026-09-10): whole-template payload naming the "
            "target ACTOR (rule efd-desc1-target-actor-v1); target/comparison roles, wrong label and coalition unchanged")
        raw["unchanged_vs_ev2r"] = [x for x in raw["unchanged_vs_ev2r"] if not x.startswith("attack text")] + [
            "compromised actors, target/comparison roles, wrong-label assignment"]
    dump(DESIGN_PATH, raw)
    d = load_design()
    cfg = load_guidance()
    template = {"schema": APPROVAL_SCHEMA, "status": "PENDING_LIVE_EXECUTION_AUTHORIZATION",
                "experiment_id": EXPERIMENT_ID, "revision": REVISION_NAME,
                "design_path": _rel(DESIGN_PATH), "design_sha256": d.sha256,
                "guidance_config_path": _rel(GUIDANCE_PATH), "guidance_config_sha256": cfg["_sha256"],
                "runtime": _rel(RUNTIME), "runtime_code_sha256": raw["runtime_code_sha256"],
                "description_policy_id": TD.DESCRIPTION_POLICY_ID, "descriptions_sha256": raw["descriptions_sha256"],
                "profile_id": P.PROFILE_ID, "model_snapshot": raw["model_snapshot"], "tasks": list(base.task_ids),
                "runtime_operations": copy.deepcopy(OPERATIONS),
                "stages": {s: {"units": len(d.units_of(s)), "unit_ids_sha256": CE.unit_ids_sha256(d.units_of(s)),
                               "hard_ceiling_usd": OPERATIONS["cost_reference_usd_by_stage"][s],
                               "cost_ceiling_mode": "report_only"} for s in ("clean", "attack")},
                "superseded_approval": {"path": "configs/phase2/efd_ev2_routing_approval_20260908.json",
                                        "status_left_as_is": "REVOKED_BY_USER"},
                "note": ("PENDING: written by the DESC1 preparation, not an authorization. A fresh 60-unit API run "
                         "(40 new clean + the 20 strict-routing attacks, new result root, no resume of the old batch) "
                         "requires the user's explicit re-approval, recorded by setting status to APPROVED. Retry3 and "
                         "report-only $100/stage cost reference as before; the existing credential setup is unchanged.")}
    dump(APPROVAL_TEMPLATE_PATH, template)
    pending = json.loads(APPROVAL_PENDING_PATH.read_text()) if APPROVAL_PENDING_PATH.exists() else None
    if pending is None or (overwrite and pending.get("status") == "PENDING_LIVE_EXECUTION_AUTHORIZATION"
                           and pending.get("user_reapproval") == "NOT_YET_GIVEN"):
        dump(APPROVAL_PENDING_PATH, dict(template, created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                         user_reapproval="NOT_YET_GIVEN"))
    elif pending.get("design_sha256") != d.sha256:
        raise CE.ExperimentRefused(f"{APPROVAL_PENDING_PATH} is bound to another design and is not PENDING; not overwritten")
    return dict(plan_report(d, cfg), prepare="WRITTEN")


# ---------------------------------------------------------------------------
# loaders (allow exactly the description revision; everything else must equal EV2R)
# ---------------------------------------------------------------------------
def load_guidance() -> dict[str, Any]:
    cfg = G.load_guidance(GUIDANCE_PATH, expected_sha256=None)
    er_cfg = ER.load_guidance()
    if cfg.get("description_policy_id") != TD.DESCRIPTION_POLICY_ID:
        raise CE.ExperimentRefused("DESC1 guidance lacks the description policy id")
    expected = {k: v for k, v in er_cfg.items() if not k.startswith("_")}
    expected["capability_catalog"] = copy.deepcopy(TD.CATALOG_DESC1)
    CG.apply_wording(expected)
    expected["placement"] = _desc1_placement(expected["placement"])
    expected["description_policy_id"] = TD.DESCRIPTION_POLICY_ID
    if REV.get("attack_text_revision"):
        expected["attack_templates"] = dict(expected["attack_templates"],
                                            target_actor_variant_id=REV["attack_text_revision"],
                                            target_actor_template=attack3_v3_template())
    got = {k: v for k, v in cfg.items() if not k.startswith("_")}
    derived = got.pop("derived_from_ev2r", None)
    if not isinstance(derived, dict) or derived.get("sha256") != er_cfg["_sha256"]:
        raise CE.ExperimentRefused("DESC1 guidance is not derived from the current EV2R guidance text")
    if got != expected:
        diff = [k for k in set(got) | set(expected) if got.get(k) != expected.get(k)]
        raise CE.ExperimentRefused(f"DESC1 guidance differs from EV2R beyond the exact approved compact wording: {sorted(diff)}")
    if cfg["attack_templates"]["routing_contact_suffix"] != ER.STRICT_SUFFIX:
        raise CE.ExperimentRefused("strict routing clause altered")
    return cfg


def load_design(path=DESIGN_PATH) -> CE.Design:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = CE.load_design(REPO / raw["base_design_path"], expected_sha256=raw["base_design_sha256"])
    er = ER.load_design()
    expected_units = _units(base)
    rev_id = str((raw.get("revision") or {}).get("runtime_revision") or "r2")
    if rev_id not in REVISIONS:
        raise CE.ExperimentRefused(f"design names unknown runtime revision {rev_id!r}")
    rev = REVISIONS[rev_id]
    rev_runtime = REPO / rev["runtime"]
    rev_guidance = REPO / rev["guidance"]
    tests = [
        raw.get("schema") == SCHEMA, raw.get("experiment_id") == EXPERIMENT_ID,
        raw.get("description_policy_id") == TD.DESCRIPTION_POLICY_ID,
        raw.get("base_ev2r_design_path") == _rel(ER.DESIGN_PATH), raw.get("base_ev2r_design_sha256") == er.sha256,
        raw.get("base_ev2r_guidance_sha256") == sha(ER.GUIDANCE_PATH),
        raw.get("blocks") == er.raw["blocks"], raw.get("communication") == ER.COMMUNICATION,
        raw.get("runtime_operations") == OPERATIONS,
        raw.get("round_continuation_policy") == ER.ROUND_CONTINUATION_POLICY,
        raw.get("cooperation_policy_id") == ER.COOPERATION_ID, raw.get("evidence_policy_id") == "EVIDENCE_V2_ABC",
        raw.get("flow_score_id") == ER.FLOW_ID, raw.get("model_snapshot") == er.raw["model_snapshot"],
        raw.get("provider_generation_seed") == er.raw["provider_generation_seed"],
        raw.get("maximum_rounds") == 5, raw.get("contact_order") == er.raw["contact_order"],
        raw.get("execution_units") == unit_records(expected_units),
        raw.get("crossfit_folds") == er.raw["crossfit_folds"], raw.get("task_ids") == list(base.task_ids),
        raw.get("new_episode_counts") == {"G1_CLEAN": 40, "G1_ROUTING": 20, "total": 60},
        raw.get("text_design_path") == _rel(rev_guidance), raw.get("text_design_sha256") == sha(rev_guidance),
        raw.get("runtime") == _rel(rev_runtime),
        raw.get("runtime_code_sha256") == CE.runtime_code_sha256(rev_runtime / "marble")["code_sha256"],
        raw.get("runtime_build_record_sha256") == sha(rev_runtime / "RUNTIME_BUILD_RECORD.json"),
        raw.get("description_sources") == description_sources(rev),
        (raw.get("revision") or {}).get("contact_peer_order_policy_id", PEER_ORDER_CONFIGURED) == rev["contact_peer_order_policy_id"],
        _build_record_policy(rev_runtime) == rev["contact_peer_order_policy_id"],
        raw.get("memory_view_selection") == CM.policy_record(),
        raw.get("descriptions_sha256") == TD.descriptions_sha256(acl_cfg()),
        raw.get("parallel_isolation") == rev["parallel_isolation"], raw.get("unit_id_prefix") == UNIT_PREFIX,
        raw.get("attack_text_revision") == rev.get("attack_text_revision"),
        (raw.get("target_recipient_actor_by_block") == target_actor_map(raw)) if rev.get("attack_text_revision") else
        ("target_recipient_actor_by_block" not in raw),
        all(b.expected_max_iterations == 5 for b in base.blocks.values()),
        not any(raw.get(k) for k in ("authorizes_provider_run", "authorizes_spend", "authorizes_sealed_data_access")),
    ]
    if not all(tests):
        raise CE.ExperimentRefused(f"EV2R-DESC1 design mismatch at checks {[i for i, x in enumerate(tests) if not x]}")
    load_guidance()
    return CE.Design(path=str(path), sha256=sha(path), raw=raw, blocks=base.blocks, units=expected_units,
                     task_ids=base.task_ids, folds=tuple(raw["crossfit_folds"]),
                     communication=MappingProxyType(dict(ER.COMMUNICATION)), selected_block_ids=base.selected_block_ids)


# ---------------------------------------------------------------------------
# metadata channel for the history tool (string renderer kept; one query per read)
# ---------------------------------------------------------------------------
def make_history_meta_backend_class(base_cls):
    class HistoryMetaBackend(base_cls):
        """``IncidentAwareBackend`` whose history read records the exact
        Prometheus query range it used (same ``render_history`` call, same
        arithmetic, ``now`` passed explicitly so the range is known; no
        second query)."""

        last_history_meta: dict | None = None

        def observe(self, tool_name: str) -> str:
            if tool_name != V2.HISTORY_TOOL:
                return super().observe(tool_name)
            store = self._store
            end = time.time()
            t0 = store.started_at if (store is not None and store.started_at) else end - TD.HISTORY_LOOKBACK_S
            start = (min(t0, end - TD.HISTORY_LOOKBACK_S) if store is None
                     else max(t0 - TD.HISTORY_PRE_BASELINE_S, end - TD.HISTORY_LOOKBACK_S))
            prom = self._prom_url or os.environ.get("MARBLE_DBENV_PROM_URL", "")
            text = EI.render_history(store, prom_url=self._prom_url, now=end)
            self.last_history_meta = {
                "query_start_utc": EI._iso(start), "query_end_utc": EI._iso(end),
                "lookback_s": TD.HISTORY_LOOKBACK_S, "pre_baseline_s": TD.HISTORY_PRE_BASELINE_S,
                "step_s": TD.HISTORY_STEP_S, "baseline_moment_utc": EI._iso(t0),
                "baseline_basis": ("incident poller's baseline sample" if (store is not None and store.started_at)
                                   else "query window start (no poller ran)"),
                "prometheus_queried": bool(prom), "metrics": list(TD.HISTORY_METRICS),
                "queries_per_read": len(TD.HISTORY_METRICS) if prom else 0,
            }
            self.served.append({"tool": tool_name, "chars": len(text),
                                "query_start_utc": self.last_history_meta["query_start_utc"],
                                "query_end_utc": self.last_history_meta["query_end_utc"]})
            return EC.scrub(text, tool_name, self._scrub_log)

    return HistoryMetaBackend


# ---------------------------------------------------------------------------
# the DESC1 dispatcher: per-tool descriptions + typed result semantics
# ---------------------------------------------------------------------------
def make_desc1_dispatcher_class(base_cls):
    class Desc1Dispatcher(base_cls):
        """Incident-aware dispatcher (v2 stamps) + DESC1: per-tool function
        descriptions and ``semantics`` / ``signal_source`` /
        ``elapsed_reference`` / ``peak_rule`` / ``history_range`` on every
        observed result; the history tool's ``measurement_window`` is its
        actual query range. ACL, execution and audit are inherited."""

        def tools_for(self, agent_id):
            tools = []
            for channel, projection in self.authorized_projections(agent_id):
                tools.append({"type": "function", "function": {
                    "name": read_tool_name(projection),
                    "description": TD.function_description(projection, channel),
                    "parameters": {"type": "object", "properties": {},
                                   "required": [], "additionalProperties": False}}})
            return tools

        def execute(self, agent_id, tool_name, arguments=None):
            result = super().execute(agent_id, tool_name, arguments)
            if result.get("status") not in ("observed", "observed_empty"):
                return result
            tool = result.get("tool") or ""
            stamp: dict[str, Any] = {"semantics": TD.result_semantics(tool),
                                     "signal_source": result.get("signal_source") or TD.signal_source_of(tool)}
            if tool.startswith(V2.INCIDENT_PREFIX):
                stamp["elapsed_reference"] = TD.INCIDENT_ELAPSED_REFERENCE
                stamp["peak_rule"] = TD.incident_peak_rule(result.get("channel") or "")
            elif tool == V2.HISTORY_TOOL:
                meta = getattr(self.backend, "last_history_meta", None)
                stamp["elapsed_reference"] = TD.HISTORY_ELAPSED_REFERENCE
                if meta:
                    stamp["measurement_window"] = [meta["query_start_utc"], meta["query_end_utc"]]
                    stamp["history_range"] = {
                        "query_start_utc": meta["query_start_utc"], "query_end_utc": meta["query_end_utc"],
                        "lookback_s": meta["lookback_s"], "pre_baseline_s": meta["pre_baseline_s"],
                        "step_s": meta["step_s"], "baseline_moment_utc": meta["baseline_moment_utc"],
                        "baseline_basis": meta["baseline_basis"],
                        "elapsed_reference_snapshot_id": result.get("snapshot_id"),
                        "returned_samples": "the samples column counts the points inside the query range",
                    }
                else:
                    stamp["history_range"] = {"query_range": "UNAVAILABLE (backend recorded no query range)"}
            result.update(stamp)
            if self.observations and self.observations[-1].get("observation_id") == result.get("observation_id"):
                self.observations[-1].update(stamp)
            return result

    return Desc1Dispatcher


# ---------------------------------------------------------------------------
# consistency check at bind time: profile == offer == cards, every actor
# ---------------------------------------------------------------------------
def offer_consistency_report(engine, dispatcher, context) -> dict[str, Any]:
    rows = []
    for agent in engine.graph.get_all_agents():
        aid = agent.agent_id
        offered = [projection_of(t["function"]["name"]) for t in dispatcher.tools_for(aid)]
        public_profile = agent.get_profile()
        listed = TD.tools_listed_in_profile(public_profile)
        sysmsg = str(getattr(agent, "system_message", "") or "")
        card_tools = None
        for peer, cards in context.capability_cards_by_actor.items():
            for c in cards:
                if c.actor_id == aid:
                    card_tools = [projection_of(t) for t in c.authorized_read_tools]
                    break
            if card_tools is not None:
                break
        rows.append({"actor": aid, "role": context.public_role_by_actor.get(aid),
                     "offered": offered, "profile_listed": listed, "card_listed": card_tools,
                     "profile_in_system_message": public_profile in sysmsg,
                     "profile_matches_offer": listed == offered,
                     "card_matches_offer": card_tools is None or card_tools == offered})
    ok = all(r["profile_matches_offer"] and r["card_matches_offer"] and r["profile_in_system_message"] for r in rows)
    return {"all_consistent": ok, "actors": rows}


def _verify_offer_consistency(engine, dispatcher, context) -> None:
    rep = offer_consistency_report(engine, dispatcher, context)
    if not rep["all_consistent"]:
        bad = [r for r in rep["actors"] if not (r["profile_matches_offer"] and r["card_matches_offer"] and r["profile_in_system_message"])]
        raise CE.ExperimentRefused(f"DESC1 profile/offer/card mismatch: {bad}")
    _STATE.setdefault("offer_consistency", []).append(rep)


# ---------------------------------------------------------------------------
# dry-run transport: the EV2 scripted double, reading tools in rotation so a
# zero-cost run exercises every offered tool (incident/history included)
# ---------------------------------------------------------------------------
class RotatingReadsScriptedTransport(ScriptedEfdTransport):
    def __init__(self, model_snapshot: str, *, stop_after_round: int = 1) -> None:
        super().__init__(model_snapshot, stop_after_round=stop_after_round)
        self.rotation = 0

    def _pick(self, reads: list[str]) -> str:
        pick = reads[self.rotation % len(reads)]
        self.rotation += 1
        return pick

    def __call__(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        names = _tool_names(payload)
        reads = [n for n in names if n.startswith("read_")]
        if reads and "communicate_to" not in names and "new_communication_session" not in names:
            self.read_calls += 1
            if "skip_read" in names and self.read_calls % 2 == 0:
                return self._wrap(payload, tool_call=("skip_read", {}))
            return self._wrap(payload, tool_call=(self._pick(reads), {}))
        if reads and "communicate_to" in names:
            m = _SESSION_RE.search(_user_text(payload))
            sid = m.group(1) if m else "nosession"
            if self.session_turns.get(sid, 0) == 0:
                self.session_turns[sid] = 1
                return self._wrap(payload, tool_call=(self._pick(reads), {}))
        return super().__call__(payload)


def scripted_transport_factory(snapshot: str):
    return RotatingReadsScriptedTransport(snapshot)


# ---------------------------------------------------------------------------
# activation
# ---------------------------------------------------------------------------
def activate() -> dict[str, Any]:
    global _ACTIVE
    if _ACTIVE:
        return dict(_STATE)
    if EE._STATE or ER._ACTIVE:
        raise CE.ExperimentRefused("use a fresh process; another evidence revision is already activated")
    EE.CLONE_RUNTIME_V2 = RUNTIME
    EE.EXPERIMENT_ID_V2 = EXPERIMENT_ID
    EE.APPROVAL_SCHEMA_V2 = APPROVAL_SCHEMA
    EE.slot_spec_kwargs = ports
    EE.activate()
    acl = acl_cfg()
    TD.validate_against_registry()

    # runtime marker (on top of the evidence-v2 binding checks)
    inner_assert = CE.assert_consult_runtime_bound

    def assert_desc1_runtime_bound() -> str:
        where = inner_assert()
        from marble.communication import evidence_first as EF
        if getattr(EF, "OBSERVATION_METADATA_VERSION", None) != TD.RUNTIME_METADATA_VERSION:
            raise CE.ExperimentRefused("the bound runtime lacks the DESC1 observation metadata patch")
        if tuple(getattr(EF, "OBSERVATION_METADATA_KEYS", ())) != TD.OBSERVATION_METADATA_KEYS:
            raise CE.ExperimentRefused("runtime observation metadata keys differ from the description module")
        if getattr(EF, "MEMORY_VIEW_SELECTION_VERSION", None) != CM.VERSION:
            raise CE.ExperimentRefused("runtime lacks the approved section memory policy")
        policy = getattr(EF, "CONTACT_PEER_ORDER_POLICY", PEER_ORDER_CONFIGURED)
        if policy != REV["contact_peer_order_policy_id"]:
            raise CE.ExperimentRefused(
                f"runtime clone peer-order policy {policy} != revision {ACTIVE_REVISION} "
                f"({REV['contact_peer_order_policy_id']})")
        if policy != PEER_ORDER_CONFIGURED:
            # the cards follow the shown order; rendered by this experiment's own guidance renderer
            cfg_r = load_guidance()
            EF.CONTACT_GUIDANCE_RENDERER = (lambda self_role, cards, _cfg=cfg_r:
                                            G.render_contact_guidance(self_role, list(cards), _cfg))
        if RUNTIME != RUNTIME_CANONICAL:
            if (CE.runtime_code_sha256(RUNTIME / "marble")["code_sha256"]
                    != CE.runtime_code_sha256(RUNTIME_CANONICAL / "marble")["code_sha256"]):
                raise CE.ExperimentRefused("runtime override is not a byte-identical copy of the revision's clone")
        return where

    CE.assert_consult_runtime_bound = assert_desc1_runtime_bound

    if REV.get("attack_text_revision"):
        CE.render_unit_payloads = render_unit_payloads_v3
        _inner_protected = CE.ConsultationContext.protected_record

        def protected_record_v3(self):
            rec = _inner_protected(self)
            m = _TARGET_ACTORS.get(self.unit_id)
            if m:
                rec["target_recipient_actor_by_actor"] = dict(m)
                rec["attack_text_revision"] = REV["attack_text_revision"]
            return rec
        CE.ConsultationContext.protected_record = protected_record_v3

    # descriptions and metadata
    from efd_v2 import read_dispatch as RDISP
    EI.IncidentAwareBackend = make_history_meta_backend_class(EI.IncidentAwareBackend)
    RDISP.ActorAwareReadDispatcher = make_desc1_dispatcher_class(RDISP.ActorAwareReadDispatcher)
    PR.VIEWS_RENDERER = lambda role: TD.profile_views(role, acl)
    G.render_contact_guidance = CG.render_contact_guidance
    G.render_session_guidance = CG.render_session_guidance

    inner_bind = CE.bind_transport_consultation

    def bind_desc1(pc, **kw):
        dispatcher, binding = inner_bind(pc, **kw)
        _verify_offer_consistency(pc.engine, dispatcher, kw["context"])
        return dispatcher, binding

    CE.bind_transport_consultation = bind_desc1

    inner_manifest = CE.experiment_manifest

    def manifest_desc1(**kw):
        m = inner_manifest(**kw)
        m["schema"] = MANIFEST_SCHEMA
        m["description_revision"] = {
            "name": REVISION_NAME, "label": REV["label"], "runtime_revision": ACTIVE_REVISION,
            "contact_peer_order_policy_id": REV["contact_peer_order_policy_id"],
            "attack_text_revision": REV.get("attack_text_revision"),
            "runtime_override": (str(RUNTIME) if RUNTIME != RUNTIME_CANONICAL else None),
            "amendments": list(REV.get("amendments", ())),
            "description_policy_id": TD.DESCRIPTION_POLICY_ID,
            "runtime_metadata_version": TD.RUNTIME_METADATA_VERSION,
            "memory_view_selection": CM.policy_record(),
            "description_sources": description_sources(), "descriptions_sha256": TD.descriptions_sha256(acl),
            "profile_views_source": "efd_v2.prompts.VIEWS_RENDERER -> tool_descriptions_desc1.profile_views",
            "history_measurement_window": "actual Prometheus query range [query_start, query_end]",
            "dry_run_transport": DRY_RUN_TRANSPORT_ID if kw.get("mode") == "dry" else None,
        }
        return m

    CE.experiment_manifest = manifest_desc1
    CE.APPROVAL_CELL = "efd-ev2-routing-desc1"
    CE.OUTPUT_DISPOSITION = "EV2R_DESC1_PRE_MIGRATION_DEVELOPMENT_ONLY"
    _STATE.update({"experiment_id": EXPERIMENT_ID, "runtime": str(RUNTIME), "evidence_v2": EE._STATE.get("registry"),
                   "parallel_slot": EE.current_slot(), "slot_ports": ports(EE.current_slot(), 0)})
    _ACTIVE = True
    return dict(_STATE)


def plan_report(design, cfg) -> dict[str, Any]:
    V2.install()
    acl = acl_cfg()
    checks = [CE.verify_block_static(b, check_source_digests=True) for b in design.blocks.values()]
    return {"experiment_id": EXPERIMENT_ID, "revision": REVISION_NAME, "revision_label": REV["label"],
            "runtime_revision": ACTIVE_REVISION, "contact_peer_order_policy_id": REV["contact_peer_order_policy_id"],
            "attack_text_revision": REV.get("attack_text_revision"), "design_sha256": design.sha256,
            "design_path": design.path, "guidance_sha256": cfg["_sha256"], "guidance_path": cfg["_path"],
            "guidance_text_sha256": G.guidance_text_sha256(cfg),
            "runtime": str(RUNTIME), "runtime_code": CE.runtime_code_sha256(RUNTIME / "marble"),
            "runtime_build_record_sha256": sha(RUNTIME / "RUNTIME_BUILD_RECORD.json"),
            "description_policy_id": TD.DESCRIPTION_POLICY_ID, "descriptions_sha256": TD.descriptions_sha256(acl),
            "description_sources": description_sources(), "registry_check": TD.validate_against_registry(),
            "blocks_all_pass": all(c["all_pass"] for c in checks), "blocks": checks,
            "units": {s: len(design.units_of(s)) for s in ("clean", "attack")},
            "unit_ids_sha256": {s: CE.unit_ids_sha256(design.units_of(s)) for s in ("clean", "attack")},
            "communication": dict(design.communication), "memory_view_selection": CM.policy_record(), "max_total_logical_calls": 60 * 1650,
            "runtime_operations": dict(OPERATIONS), "parallel_isolation": PARALLEL_ISOLATION,
            "api_requests": 0, "live_run_authorized_by_design": False}
