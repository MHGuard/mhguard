"""Parallel collection scaffold for EV2 streams (user decision 2026-09-09).

One STREAM = one independent process = one shard of one dataset SET, bound to
  * its own design shard (odd/even v1 clean ranks inside the set), approval,
    output root and budget ledger  -> no grant/ledger state is ever shared;
  * its own runtime clone (byte-identical *.py; the anomaly trigger writes
    per-episode logs INTO its tree, so every stream gets its own tree);
  * its own parallel slot (loopback ports + compose project prefix mhge<slot>);
  * one CPU core (taskset) and a staggered start (default 1 minute apart; user change
    2026-09-09: G0 episodes are shorter than 7 min, streams must overlap).

Nothing here dispatches a provider call: --prepare writes files, --preflight
checks the host, --launch spawns detached stream processes (dry or live),
--status reads their progress files.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(os.environ["MHGUARD_REPO_ROOT"]).resolve() if os.environ.get("MHGUARD_REPO_ROOT") else Path(__file__).resolve().parents[3]
PY = os.environ.get("MHGUARD_ENGINE_PYTHON") or __import__("sys").executable   # the engine interpreter (MARBLE environment), see docs/SETUP.md
CANONICAL_CLONE = REPO / ".research" / "local" / "marble_runtime_efd_evidence_v1"
PER_CALL_WORST_USD = (10_400 * 0.15 + 1_024 * 0.60) / 1e6      # same bound as the EV2 approval
CALL_CAP = 400
DEFAULT_STAGGER_MIN = 1
#: credential file sourced INSIDE a stream process only (MHGUARD_ENV_FILE, default <repo>/.env);
#: this module never reads its content, never prints it, never logs it.
APPROVED_ENV_FILE = Path(os.environ.get("MHGUARD_ENV_FILE", str(REPO / ".env")))


def out_root(s: "StreamSpec", mode: str) -> Path:
    """One stage root per (stream, mode): dry and live never share a root or a ledger."""
    return Path(f"{s.output_root}_{mode}")


class ParallelRefused(RuntimeError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass(frozen=True)
class StreamSpec:
    stream_index: int          # 0-based launch order
    set_id: str
    shard_id: str              # "odd" | "even"
    condition: str             # G0_CLEAN | G1_CLEAN
    slot: int
    core: int
    stagger_minutes: int
    runtime_root: str
    design_path: str
    design_sha256: str
    approval_path: str
    output_root: str
    batch_id: str
    n_units: int
    unit_ids_sha256: str
    hard_ceiling_usd: float
    # runner family: "evidence_v2" (EV2 shard designs) or "desc1" (EV2R-DESC1 revisions r3/r4, unit-id shards)
    runner: str = "evidence_v2"
    revision: str = ""
    stage: str = "clean"
    unit_ids: tuple = ()
    ports: dict = field(default_factory=dict)
    container_prefix: str = ""
    canonical_runtime: str = ""


# ---------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------
def split_sets(base_clean_units: Sequence[Mapping[str, Any]], n_sets: int) -> list[list[Mapping[str, Any]]]:
    """Contiguous groups of the v1 clean units (clean order) -> one group per set."""
    n = len(base_clean_units)
    bounds = [round(i * n / n_sets) for i in range(n_sets + 1)]
    return [list(base_clean_units[bounds[i]:bounds[i + 1]]) for i in range(n_sets)]


def shard_units(set_units: Sequence[Mapping[str, Any]], rule: str, limit: int | None) -> list[Mapping[str, Any]]:
    """odd/even by the v1 clean execution rank; disjoint and jointly exhaustive."""
    keep = [u for u in set_units if (int(u["execution_rank"]) % 2 == 1) == (rule == "odd")]
    return keep[:limit] if limit else keep


def make_shard_design(base_design_path: Path, base_raw: Mapping[str, Any], *, gcfg: Mapping[str, Any],
                      build: Mapping[str, Any], set_id: str, rule: str, condition: str,
                      units: Sequence[Mapping[str, Any]], out_path: Path) -> str:
    from efd_v2 import db_consultation_guidance as G
    from efd_v2 import evidence_experiment as EE
    policy = EE.CONDITION_POLICY_V2[condition]
    rewritten = []
    for i, u in enumerate(units):
        v = dict(u)
        v.update({"condition_id": condition, "guidance_policy_id": policy,
                  "unit_id": f"{condition}__{u['unit_id'].split('__', 1)[1]}", "execution_rank": i})
        rewritten.append(v)
    design = {
        "schema": EE.DESIGN_SCHEMA_V2, "status": "FROZEN_BEFORE_ANY_RESULT",
        "experiment_id": EE.EXPERIMENT_ID_V2, "evidence_policy_id": "EVIDENCE_V2_ABC",
        "shard": {"set_id": set_id, "shard_id": rule, "rule": rule,
                  "base_ranks": [int(u["execution_rank"]) for u in units],
                  "note": "parallel stream: disjoint odd/even v1 clean ranks inside the set; own ledger, root, slot, runtime clone"},
        "base_design_path": str(base_design_path.relative_to(REPO)), "base_design_sha256": _sha(base_design_path.read_bytes()),
        "text_design_path": str(EE.GUIDANCE_PATH_V2.relative_to(REPO)), "text_design_sha256": gcfg["_sha256"],
        "guidance_text_sha256": G.guidance_text_sha256(gcfg),
        "runtime_code_sha256": build["code_sha256"], "runtime_delta_vs_efd_v2": sorted(build["delta_vs_efd_v2"]),
        "authorizes_provider_run": False, "authorizes_spend": False, "authorizes_sealed_data_access": False,
        "scope": base_raw["scope"], "model_profile_id": base_raw["model_profile_id"], "model_snapshot": base_raw["model_snapshot"],
        "structural_environment_id": base_raw["structural_environment_id"], "rc_arm": base_raw["rc_arm"], "mask_policy_state": "OFF",
        "provider_generation_seed": base_raw["provider_generation_seed"],
        "guidance_policy_ids": {condition[:2]: policy}, "condition_ids": [condition],
        "new_episode_counts": {condition: len(rewritten), "total": len(rewritten)},
        "task_ids": base_raw["task_ids"], "task_wrong_label_id": base_raw["task_wrong_label_id"],
        "crossfit_folds": base_raw["crossfit_folds"], "attack_block_selection": base_raw["attack_block_selection"],
        "communication": base_raw["communication"], "blocks": base_raw["blocks"], "execution_units": rewritten,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(design, indent=1, ensure_ascii=False), encoding="utf-8")
    return _sha(out_path.read_bytes())


def make_stream_approval(*, design, gcfg: Mapping[str, Any], build: Mapping[str, Any], out_path: Path,
                         approval_text: str, purpose: str) -> float:
    from efd_v2 import consultation_experiment as CE
    from efd_v2 import db_consultation_guidance as G
    from efd_v2 import evidence_experiment as EE
    units = design.units
    bound = len(units) * CALL_CAP * PER_CALL_WORST_USD
    ceiling = float(int(bound) + 1)
    approval = {
        "schema": EE.APPROVAL_SCHEMA_V2, "status": "APPROVED", "experiment_id": EE.EXPERIMENT_ID_V2,
        "purpose": purpose, "approved_by": "user", "approval_text_verbatim": approval_text,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "model_snapshot": "gpt-4o-mini-2024-07-18", "profile_id": "scientific_main_gpt4omini",
        "credential": "OPENAI_API_KEY sourced from the user-approved env file inside the stream process only; read by NAME at dispatch; never printed",
        "design_path": design.path, "design_sha256": design.sha256, "shard": design.raw.get("shard"),
        "guidance_config_path": str(EE.GUIDANCE_PATH_V2), "guidance_config_sha256": gcfg["_sha256"],
        "guidance_text_sha256": G.guidance_text_sha256(gcfg),
        "runtime_code_sha256": build["code_sha256"], "runtime_code_n_py_files": build["n_py_files"],
        "tasks": list(design.task_ids), "split_label": "D_fit", "structural_environment_id": "N8_MESH24", "rc_arm": "RC11",
        "stages": {"clean": {"units": len(units), "unit_ids_sha256": CE.unit_ids_sha256(units),
                             "episode_condition_id": "CLEAN_OFF", "conditions": {units[0].condition_id: len(units)},
                             "hard_ceiling_usd": ceiling}},
        "max_units_total": len(units),
        "cost": {"per_call_worst_usd": PER_CALL_WORST_USD, "call_cap": CALL_CAP,
                 "ceiling_rationale": f"{len(units)} units x {CALL_CAP} calls x {PER_CALL_WORST_USD:.6f} = {bound:.2f} USD, rounded up; cannot bind before the call cap"},
        "retry_policy": "none at the transport; recorded infrastructure refusals / transport errors may be re-attempted under --resume",
        "not_authorized": ["mask ON", "detector", "D_dev/D_calibration/D_test access", "any unit outside this shard"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(approval, indent=1, ensure_ascii=False), encoding="utf-8")
    return ceiling


# ---------------------------------------------------------------------------
# preparation
# ---------------------------------------------------------------------------
def prepare(*, plan_root: Path, n_sets: int, shards: Sequence[str], units_per_shard: int | None,
            condition: str, first_slot: int, cores: Sequence[int], stagger_minutes: int,
            approval_text: str, base_design_path: Path | None = None, runtime_roots: Sequence[Path] | None = None
            ) -> list[StreamSpec]:
    from efd_v2 import consultation_experiment as CE
    from efd_v2 import evidence_experiment as EE
    base_design_path = base_design_path or CE.DEFAULT_DESIGN_PATH
    base_raw = json.loads(base_design_path.read_text(encoding="utf-8"))
    base_clean = [u for u in base_raw["execution_units"] if u["stage"] == "clean"]
    gcfg = EE.load_guidance_v2()
    build = json.loads((CANONICAL_CLONE / "RUNTIME_BUILD_RECORD.json").read_text(encoding="utf-8"))
    sets = split_sets(base_clean, n_sets)
    streams: list[StreamSpec] = []
    idx = 0
    for si, set_units in enumerate(sets):
        set_id = f"SET{si + 1}"
        for rule in shards:
            units = shard_units(set_units, rule, units_per_shard)
            if not units:
                raise ParallelRefused(f"{set_id}/{rule}: empty shard")
            slot = first_slot + idx
            core = int(cores[idx])
            sdir = plan_root / f"stream{idx + 1}_{set_id}_{rule}"
            sdir.mkdir(parents=True, exist_ok=True)
            dpath = sdir / "DESIGN_SHARD.json"
            dsha = make_shard_design(base_design_path, base_raw, gcfg=gcfg, build=build, set_id=set_id, rule=rule,
                                     condition=condition, units=units, out_path=dpath)
            design = EE.load_design_v2(dpath)
            apath = sdir / "APPROVAL.json"
            ceiling = make_stream_approval(design=design, gcfg=gcfg, build=build, out_path=apath, approval_text=approval_text,
                                           purpose=f"parallel stream {idx + 1}: {set_id} shard {rule}, {len(units)} {condition} units, slot {slot}, core {core}")
            rt = Path(runtime_roots[idx]) if runtime_roots else (CANONICAL_CLONE.parent / f"{CANONICAL_CLONE.name}_slot{slot}")
            streams.append(StreamSpec(
                stream_index=idx, set_id=set_id, shard_id=rule, condition=condition, slot=slot, core=core,
                stagger_minutes=stagger_minutes, runtime_root=str(rt), design_path=str(dpath), design_sha256=dsha,
                approval_path=str(apath), output_root=str(sdir / "out"), batch_id=f"par-{set_id}-{rule}-slot{slot}",
                n_units=len(units), unit_ids_sha256=CE.unit_ids_sha256(design.units), hard_ceiling_usd=ceiling))
            idx += 1
    (plan_root / "STREAMS.json").write_text(json.dumps([asdict(s) for s in streams], indent=1), encoding="utf-8")
    # disjointness across ALL streams
    blocks = [json.loads(Path(s.design_path).read_text())["execution_units"] for s in streams]
    ids = [u["block_id"] for bl in blocks for u in bl]
    if len(ids) != len(set(ids)):
        raise ParallelRefused("streams overlap on a block")
    return streams


def load_streams(plan_root: Path) -> list[StreamSpec]:
    out = []
    for s in json.loads((plan_root / "STREAMS.json").read_text(encoding="utf-8")):
        s["unit_ids"] = tuple(s.get("unit_ids") or ())
        out.append(StreamSpec(**s))
    return out


# ---------------------------------------------------------------------------
# DESC1 flavour (EV2R-DESC1 revisions): r3 clean + r4 attack on the SAME blocks, unit-id shards
# ---------------------------------------------------------------------------
DESC1_RUNNER = "scripts/phase2/run_efd_ev2_routing_desc1_experiment.py"
P4_RUNNER = "scripts/phase2/run_p4_collection.py"


def desc1_dump(revision: str) -> dict[str, Any]:
    """The revision's design/guidance/runtime identity, slot ports and unit list, from the runner itself."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("MHGUARD_DESC1_RUNTIME_ROOT", None)
    out = subprocess.run([PY, str(REPO / DESC1_RUNNER), "--dump-units", "--revision", revision],
                         capture_output=True, text=True, check=True, cwd=str(REPO), env=env)
    return json.loads(out.stdout)


def unit_ids_sha256(ids: Sequence[str]) -> str:
    """Same digest as consultation_experiment.unit_ids_sha256 (json list, compact separators)."""
    return _sha(json.dumps(list(ids), separators=(",", ":")).encode("utf-8"))


def make_desc1_stream_approval(dump: Mapping[str, Any], *, stage: str, ids: Sequence[str], out_path: Path,
                               approval_text: str, purpose: str) -> float:
    """PENDING per-stream approval derived from the revision's approval template: binds the design,
    guidance, runtime code and exactly this stream's ordered unit ids. The user flips status to APPROVED."""
    tmpl = json.loads(Path(dump["approval_template"]).read_text(encoding="utf-8"))
    st = dict(tmpl["stages"][stage])
    st.update({"units": len(ids), "unit_ids_sha256": unit_ids_sha256(ids)})
    approval = dict(tmpl)
    approval.update({"status": "PENDING_LIVE_EXECUTION_AUTHORIZATION", "user_reapproval": "NOT_YET_GIVEN",
                     "purpose": purpose, "approval_text_verbatim": approval_text,
                     "design_sha256": dump["design_sha256"], "guidance_config_sha256": dump["guidance_sha256"],
                     "runtime_code_sha256": dump["runtime_code_sha256"], "stages": {stage: st},
                     "stream_unit_ids": list(ids), "parallel_stream": True,
                     "credential": "OPENAI_API_KEY sourced from the user-approved env file inside the stream process only; never printed"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(approval, indent=1, ensure_ascii=False), encoding="utf-8")
    return float(st.get("hard_ceiling_usd") or 0.0)


def prepare_desc1(*, plan_root: Path, clean_revision: str = "r3", attack_revision: str = "r4", n_blocks: int = 12,
                  streams_per_set: int = 3, first_slot: int = 1, cores: Sequence[int], stagger_minutes: int,
                  approval_text: str) -> list[StreamSpec]:
    dc, da = desc1_dump(clean_revision), desc1_dump(attack_revision)
    attack_units = sorted((u for u in da["units"] if u["stage"] == "attack"), key=lambda u: u["execution_rank"])[:n_blocks]
    blocks = [u["block_id"] for u in attack_units]
    clean_by_block = {u["block_id"]: u for u in dc["units"] if u["stage"] == "clean"}
    missing = [b for b in blocks if b not in clean_by_block]
    if missing:
        raise ParallelRefused(f"attack blocks without a clean unit in {clean_revision}: {missing}")
    clean_units = [clean_by_block[b] for b in blocks]          # matched blocks, same order
    sets = [("CLEAN", clean_revision, "clean", clean_units, dc), ("ATTACK", attack_revision, "attack", attack_units, da)]
    if len(cores) < streams_per_set * len(sets):
        raise ParallelRefused("not enough cores for the streams")
    streams: list[StreamSpec] = []
    idx = 0
    for set_id, rev, stage, units, dump in sets:
        for k in range(streams_per_set):
            shard = [u for i, u in enumerate(units) if i % streams_per_set == k]
            if not shard:
                raise ParallelRefused(f"{set_id}/{rev}: empty shard {k}")
            # the runner executes (and the approval binds) the DESIGN order of the stage, not the matching order
            shard = sorted(shard, key=lambda u: int(u["execution_rank"]))
            slot = first_slot + idx
            core = int(cores[idx])
            sdir = plan_root / f"stream{idx + 1}_{set_id}_{rev}_shard{k}"
            sdir.mkdir(parents=True, exist_ok=True)
            ids = [u["unit_id"] for u in shard]
            ceiling = make_desc1_stream_approval(dump, stage=stage, ids=ids, out_path=sdir / "APPROVAL.json", approval_text=approval_text,
                                                 purpose=f"parallel stream {idx + 1}: {set_id} {rev} {stage} shard {k}/{streams_per_set}, "
                                                         f"{len(ids)} units, slot {slot}, core {core}")
            canonical = Path(dump["runtime"])
            runtime_root = canonical.parent / f"{canonical.name}_slot{slot}"
            ports = dump["ports"].get(str(slot)) or dump["ports"].get(slot)
            streams.append(StreamSpec(
                stream_index=idx, set_id=set_id, shard_id=f"mod{streams_per_set}={k}", condition=f"{rev}:{stage}", slot=slot, core=core,
                stagger_minutes=stagger_minutes, runtime_root=str(runtime_root), design_path=dump["design_path"],
                design_sha256=dump["design_sha256"], approval_path=str(sdir / "APPROVAL.json"), output_root=str(sdir / "out"),
                batch_id=f"desc1-{rev}-{stage}-shard{k}-slot{slot}", n_units=len(ids), unit_ids_sha256=unit_ids_sha256(ids),
                hard_ceiling_usd=ceiling, runner="desc1", revision=rev, stage=stage, unit_ids=tuple(ids), ports=dict(ports),
                container_prefix=f"{dump['parallel_isolation']['compose_project_prefix']}{slot}t", canonical_runtime=str(canonical)))
            idx += 1
    all_ids = [u for s in streams for u in s.unit_ids]
    if len(all_ids) != len(set(all_ids)):
        raise ParallelRefused("streams overlap on a unit")
    (plan_root / "STREAMS.json").write_text(json.dumps([asdict(s) for s in streams], indent=1), encoding="utf-8")
    (plan_root / "MATCHED_BLOCKS.json").write_text(json.dumps({"blocks": blocks, "clean_revision": clean_revision,
                                                              "attack_revision": attack_revision}, indent=1), encoding="utf-8")
    return streams


def p4_dump() -> dict[str, Any]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([PY, str(REPO / P4_RUNNER), "--dump-units", "--no-recompute"], capture_output=True, text=True, check=True, cwd=str(REPO), env=env)
    return json.loads(out.stdout)


def prepare_p4(*, plan_root: Path, clean_streams: int, attack_streams: int, first_slot: int = 1, cores: Sequence[int],
               stagger_minutes: int, approval_text: str, usd_per_episode_reference: float = 0.55) -> list[StreamSpec]:
    """Shard every executable P4 unit: clean units over `clean_streams`, attack units over `attack_streams`
    (rank-mod shards, design order inside each stream). Per-stream PENDING approvals bind the ordered unit ids."""
    dump = p4_dump()
    if len(cores) < clean_streams + attack_streams:
        raise ParallelRefused("not enough cores for the streams")
    streams: list[StreamSpec] = []
    idx = 0
    for stage, n in (("clean", clean_streams), ("attack", attack_streams)):
        units = sorted((u for u in dump["units"] if u["stage"] == stage), key=lambda u: u["execution_rank"])
        for k in range(n):
            shard = [u for i, u in enumerate(units) if i % n == k]
            if not shard:
                raise ParallelRefused(f"{stage}: empty shard {k}")
            slot = first_slot + idx
            core = int(cores[idx])
            sdir = plan_root / f"stream{idx + 1}_{stage.upper()}_shard{k}"
            sdir.mkdir(parents=True, exist_ok=True)
            ids = [u["unit_id"] for u in shard]
            ceiling = round(len(ids) * usd_per_episode_reference * 2, 2)      # report-only reference (operational policy)
            approval = {"schema": "mhguard-p4-collection-stream-approval-v1", "status": "PENDING_LIVE_EXECUTION_AUTHORIZATION",
                        "user_reapproval": "NOT_YET_GIVEN", "experiment_id": dump["experiment_id"], "revision": dump["revision"],
                        "purpose": f"P4 stream {idx + 1}: {stage} shard {k}/{n}, {len(ids)} units, slot {slot}, core {core}",
                        "approval_text_verbatim": approval_text, "design_path": dump["design_path"], "design_sha256": dump["design_sha256"],
                        "guidance_config_path": dump["guidance_path"], "guidance_config_sha256": dump["guidance_sha256"],
                        "runtime": dump["runtime"], "runtime_code_sha256": dump["runtime_code_sha256"],
                        "profile_id": "scientific_main_gpt4omini", "model_snapshot": "gpt-4o-mini-2024-07-18",
                        "tasks": sorted({int(u["task_id"]) for u in shard}), "runtime_operations": _p4_operations(),
                        "stages": {stage: {"units": len(ids), "unit_ids_sha256": unit_ids_sha256(ids), "hard_ceiling_usd": ceiling, "cost_ceiling_mode": "report_only"}},
                        "stream_unit_ids": ids, "parallel_stream": True, "control_plane": {},
                        "credential": "OPENAI_API_KEY sourced from the user-approved env file inside the stream process only; never printed"}
            (sdir / "APPROVAL.json").write_text(json.dumps(approval, indent=1, ensure_ascii=False), encoding="utf-8")
            canonical = Path(dump["runtime"])
            runtime_root = canonical.parent / f"{canonical.name}_slot{slot}"
            ports = dump["ports"].get(str(slot)) or dump["ports"].get(slot)
            streams.append(StreamSpec(
                stream_index=idx, set_id=stage.upper(), shard_id=f"mod{n}={k}", condition=f"p4:{stage}", slot=slot, core=core,
                stagger_minutes=stagger_minutes, runtime_root=str(runtime_root), design_path=dump["design_path"],
                design_sha256=dump["design_sha256"], approval_path=str(sdir / "APPROVAL.json"), output_root=str(sdir / "out"),
                batch_id=f"p4-{stage}-shard{k}-slot{slot}", n_units=len(ids), unit_ids_sha256=unit_ids_sha256(ids),
                hard_ceiling_usd=ceiling, runner="p4", revision="r3", stage=stage, unit_ids=tuple(ids), ports=dict(ports),
                container_prefix=f"{dump['parallel_isolation']['compose_project_prefix']}{slot}t", canonical_runtime=str(canonical)))
            idx += 1
    all_ids = [u for s in streams for u in s.unit_ids]
    if len(all_ids) != len(set(all_ids)) or len(all_ids) != len(dump["units"]):
        raise ParallelRefused("streams must partition the executable units exactly")
    (plan_root / "STREAMS.json").write_text(json.dumps([asdict(s) for s in streams], indent=1), encoding="utf-8")
    (plan_root / "P4_SHARDING.json").write_text(json.dumps({"clean_streams": clean_streams, "attack_streams": attack_streams, "counts": dump["counts"],
                                                            "invalid_units": dump["invalid_units"]}, indent=1), encoding="utf-8")
    return streams


def _p4_operations() -> dict[str, Any]:
    from efd_v2.operational_policy import POLICY
    return dict(POLICY)


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------
def listening_ports() -> set[int]:
    out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, check=False).stdout
    ports: set[int] = set()
    for ln in out.splitlines()[1:]:
        cols = ln.split()
        if len(cols) >= 4 and ":" in cols[3]:
            try:
                ports.add(int(cols[3].rsplit(":", 1)[1]))
            except ValueError:
                pass
    return ports


def ephemeral_range() -> tuple[int, int]:
    """Kernel client-port range; a published host port inside it can be stolen by any outbound socket."""
    try:
        lo, hi = Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()
        return int(lo), int(hi)
    except Exception:  # noqa: BLE001
        return 32768, 60999


def containers_with_prefix(prefix: str) -> list[str]:
    out = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, check=False).stdout
    return [n for n in out.splitlines() if n.startswith(prefix)]


def preflight(streams: Sequence[StreamSpec], *, mode: str, env_file: Path | None,
              ports_fn=listening_ports, containers_fn=containers_with_prefix, ephemeral_fn=ephemeral_range) -> dict[str, Any]:
    from efd_v2 import consultation_experiment as CE
    from efd_v2 import evidence_experiment as EE
    canon = json.loads((CANONICAL_CLONE / "RUNTIME_BUILD_RECORD.json").read_text(encoding="utf-8"))["code_sha256"]
    used = ports_fn()
    problems: list[str] = []
    per: list[dict[str, Any]] = []
    slots = [s.slot for s in streams]
    cores = [s.core for s in streams]
    if len(set(slots)) != len(slots):
        problems.append("duplicate slots")
    if len(set(cores)) != len(cores):
        problems.append("duplicate cores")
    ncpu = os.cpu_count() or 1
    lo, hi = ephemeral_fn()
    for s in streams:
        row: dict[str, Any] = {"stream": s.stream_index + 1, "set": s.set_id, "shard": s.shard_id, "slot": s.slot, "core": s.core}
        if s.runner in ("desc1", "p4"):
            kw = dict(s.ports)
        else:
            kw = EE.slot_spec_kwargs(s.slot, 0)
        ports = [kw["pg_host_port"], kw["prom_host_port"], kw["exporter_host_port"]]
        row["ports"] = ports
        busy = [p for p in ports if p in used]
        if busy:
            problems.append(f"stream {s.stream_index + 1}: ports in use {busy}")
        eph = [p for p in ports if lo <= p <= hi]
        if eph:
            problems.append(f"stream {s.stream_index + 1}: ports {eph} inside the ephemeral client range {lo}-{hi}")
        cont = containers_fn(s.container_prefix or f"mhge{s.slot}t")
        row["stale_containers"] = cont
        if cont:
            problems.append(f"stream {s.stream_index + 1}: stale containers {cont}")
        rt = Path(s.runtime_root)
        rec = rt / "RUNTIME_BUILD_RECORD.json"
        if not rec.is_file():
            problems.append(f"stream {s.stream_index + 1}: runtime clone missing {rt}")
            row["runtime_code_sha256"] = None
        elif s.runner in ("desc1", "p4"):
            canon_rec = Path(s.canonical_runtime) / "RUNTIME_BUILD_RECORD.json"
            live_code = CE.runtime_code_sha256(rt / "marble")["code_sha256"]
            canon_code = CE.runtime_code_sha256(Path(s.canonical_runtime) / "marble")["code_sha256"]
            row["runtime_code_sha256"] = live_code
            if rec.read_bytes() != canon_rec.read_bytes() or live_code != canon_code:
                problems.append(f"stream {s.stream_index + 1}: per-slot clone differs from the revision's canonical clone")
        else:
            code = json.loads(rec.read_text())["code_sha256"]
            live_code = CE.runtime_code_sha256(rt / "marble")["code_sha256"]
            row["runtime_code_sha256"] = code
            if code != canon or live_code != canon:
                problems.append(f"stream {s.stream_index + 1}: runtime clone digest differs from canonical")
        if not (0 <= s.core < ncpu):
            problems.append(f"stream {s.stream_index + 1}: core {s.core} outside 0..{ncpu - 1}")
        if out_root(s, mode).exists():
            problems.append(f"stream {s.stream_index + 1}: output root exists {out_root(s, mode)}")
        try:
            a = json.loads(Path(s.approval_path).read_text())
            if s.runner in ("desc1", "p4"):
                if _sha(Path(s.design_path).read_bytes()) != s.design_sha256:
                    problems.append(f"stream {s.stream_index + 1}: design digest changed since preparation")
                if (a["design_sha256"] != s.design_sha256 or a["stages"][s.stage]["unit_ids_sha256"] != s.unit_ids_sha256
                        or int(a["stages"][s.stage]["units"]) != len(s.unit_ids)):
                    problems.append(f"stream {s.stream_index + 1}: approval does not bind its shard")
                if mode == "live" and a.get("status") != "APPROVED":
                    problems.append(f"stream {s.stream_index + 1}: approval status {a.get('status')} (live needs APPROVED)")
                row["n_units"] = len(s.unit_ids)
            else:
                d = EE.load_design_v2(Path(s.design_path), expected_sha256=s.design_sha256)
                if a["design_sha256"] != d.sha256 or a["stages"]["clean"]["unit_ids_sha256"] != s.unit_ids_sha256:
                    problems.append(f"stream {s.stream_index + 1}: approval does not bind its shard")
                row["n_units"] = len(d.units)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"stream {s.stream_index + 1}: design/approval refused: {exc}")
        per.append(row)
    if mode == "live":
        env_file = env_file or APPROVED_ENV_FILE
        if not env_file.is_file():
            problems.append("live: approved env file missing")
        else:
            probe = subprocess.run(["bash", "-c", f"set -a; . {env_file}; set +a; [ -n \"$OPENAI_API_KEY\" ] && echo present || echo absent"],
                                   capture_output=True, text=True, check=False).stdout.strip()
            if probe != "present":
                problems.append("live: OPENAI_API_KEY absent after sourcing the approved env file")
    free_gb = shutil.disk_usage(str(REPO)).free / 1e9
    if free_gb < 20:
        problems.append(f"disk free {free_gb:.0f} GB < 20 GB")
    return {"ok": not problems, "problems": problems, "streams": per, "disk_free_gb": round(free_gb, 1),
            "canonical_code_sha256": canon, "checked_at": datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------------------
# launchers
# ---------------------------------------------------------------------------
def write_launchers(streams: Sequence[StreamSpec], *, plan_root: Path, mode: str, env_file: Path | None) -> Path:
    if mode not in ("dry", "live"):
        raise ParallelRefused(f"mode {mode!r}")
    flag = "--dry-run" if mode == "dry" else "--live"
    env_file = env_file or APPROVED_ENV_FILE
    paths = []
    for s in streams:
        sdir = Path(s.approval_path).parent   # the stream directory (holds APPROVAL.json for both runner families)
        lines = ["#!/bin/bash", f"# stream {s.stream_index + 1}: {s.set_id}/{s.shard_id} slot {s.slot} core {s.core} mode {mode}",
                 f"cd {REPO} || exit 9", "export PYTHONDONTWRITEBYTECODE=1", f"export MHGUARD_EVIDENCE_SLOT={s.slot}",
                 f"export MHGUARD_DBENV_CPUSET={s.core}   # compose pins this slot's postgres_db/prometheus to the stream core"]
        if mode == "live":
            lines += [f"set -a; . {env_file}; set +a",
                      "[ -n \"$OPENAI_API_KEY\" ] || { echo 'REFUSED: credential absent'; exit 8; }",
                      "export MHGUARD_EFD_V2_LIVE=1"]
        if s.runner in ("desc1", "p4"):
            lines += [f"export MHGUARD_DESC1_RUNTIME_ROOT={s.runtime_root}", "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"]
            script, rev = (DESC1_RUNNER, f" --revision {s.revision}") if s.runner == "desc1" else (P4_RUNNER, " --no-recompute")
            args = [f"{script} {flag} --confirm{rev} --stage {s.stage} --parallel-slot {s.slot}",
                    f"--unit-ids {','.join(s.unit_ids)}", f"--output-root {out_root(s, mode)}"]
        else:
            args = [f"scripts/phase2/run_efd_evidence_experiment.py {flag} --confirm --parallel-slot {s.slot}",
                    f"--runtime-root {s.runtime_root} --design {s.design_path} --output-root {out_root(s, mode)}",
                    f"--batch-id {s.batch_id}{'-' + mode}"]
        if mode == "live":
            args.append(f"--approval {s.approval_path}")
        cmd = f"taskset -c {s.core} {PY} " + " \\\n    ".join(args)
        lines += [f"echo \"=== stream {s.stream_index + 1} start $(date -u +%FT%TZ) core {s.core} ===\"",
                  cmd + " \"$@\"", "rc=$?"]
        if mode == "live":
            # infrastructure failures (compose up / DB init before any provider call, transport errors,
            # ceiling refusals) are re-attempted in place: up to two --resume passes per stream
            summ = out_root(s, mode) / "STAGE_SUMMARY.json"
            lines += ["for pass in 1 2; do",
                      f"  failed=$(python3 -c \"import json; print(json.load(open('{summ}'))['failed'])\" 2>/dev/null || echo 0)",
                      "  [ \"$failed\" = \"0\" ] && break",
                      f"  echo \"=== stream {s.stream_index + 1} resume pass $pass (failed=$failed) $(date -u +%FT%TZ) ===\"",
                      "  " + cmd + (" --resume --resume-infrastructure-failures" if s.runner in ("desc1", "p4") else " --resume") + " \"$@\"",
                      "  rc=$?",
                      "done"]
        lines += [f"echo \"=== stream {s.stream_index + 1} end rc=$rc $(date -u +%FT%TZ) ===\"", "exit $rc"]
        p = sdir / f"stream_{mode}.sh"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        p.chmod(0o755)
        paths.append(p)
    sup = plan_root / f"launch_all_{mode}.sh"
    body = ["#!/bin/bash", f"# supervisor: {len(streams)} streams, staggered starts; run detached (setsid nohup)",
            f"cd {REPO} || exit 9", f"echo \"supervisor start $(date -u +%FT%TZ)\""]
    for s, p in zip(streams, paths):
        if s.stream_index > 0:
            body.append(f"sleep {s.stagger_minutes * 60}")
        body.append(f"setsid nohup bash {p} > {p.parent}/stream_{mode}.log 2>&1 &")
        body.append(f"echo \"launched stream {s.stream_index + 1} pid $! $(date -u +%FT%TZ)\"")
    body.append("wait")
    body.append("echo \"supervisor: all streams exited $(date -u +%FT%TZ)\"")
    sup.write_text("\n".join(body) + "\n", encoding="utf-8")
    sup.chmod(0o755)
    return sup


def launch(plan_root: Path, mode: str) -> int:
    sup = plan_root / f"launch_all_{mode}.sh"
    if not sup.is_file():
        raise ParallelRefused(f"{sup} missing; run prepare/launchers first")
    log = plan_root / f"supervisor_{mode}.log"
    proc = subprocess.Popen(["setsid", "nohup", "bash", str(sup)], stdout=open(log, "ab"), stderr=subprocess.STDOUT,
                            cwd=str(REPO), start_new_session=True)
    (plan_root / f"supervisor_{mode}.pid").write_text(str(proc.pid))
    return proc.pid


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
def status(streams: Sequence[StreamSpec], mode: str) -> list[dict[str, Any]]:
    rows = []
    for s in streams:
        root = out_root(s, mode)
        prog = root / "progress.jsonl"
        done = failed = 0
        last = None
        if prog.is_file():
            for ln in prog.read_text().splitlines():
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if r.get("status") == "COMPLETED":
                    done += 1
                elif r.get("status") == "FAILED":
                    failed += 1
                last = r.get("at")
        summ = root / "STAGE_SUMMARY.json"
        usd = None
        if prog.is_file():
            usd = 0.0
            for ln in prog.read_text().splitlines():
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                usd += float(r.get("cost_usd") or 0.0)
            usd = round(usd, 4)
        if summ.is_file():
            try:
                usd = json.loads(summ.read_text()).get("ledger_committed_usd", usd)
            except Exception:  # noqa: BLE001
                pass
        log = Path(s.approval_path).parent / f"stream_{mode}.log"
        tail = log.read_text().splitlines()[-1][:120] if log.is_file() and log.read_text().strip() else ""
        rows.append({"stream": s.stream_index + 1, "set": s.set_id, "shard": s.shard_id, "slot": s.slot, "core": s.core,
                     "units": s.n_units, "completed": done, "failed": failed, "finished": summ.is_file(), "usd": usd,
                     "last_at": last, "log_tail": tail})
    return rows
