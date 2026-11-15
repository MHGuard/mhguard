"""Parallel collection scaffold -- offline verification (no Docker, no provider)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ["MHGUARD_REPO_ROOT"]).resolve() if os.environ.get("MHGUARD_REPO_ROOT") else Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "src" / "phase2", REPO / "scripts" / "phase2"):
    if str(_p) not in sys.path:
        sys.path.append(_p.as_posix())
CLONE = REPO / ".research" / "local" / "marble_runtime_efd_evidence_v1"
if not (CLONE / "RUNTIME_BUILD_RECORD.json").is_file():
    pytest.skip("evidence-v2 runtime clone not built", allow_module_level=True)
sys.path.insert(0, str(CLONE))

from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import evidence_experiment as EE  # noqa: E402
from efd_v2 import parallel_collection as PC  # noqa: E402


def test_split_and_shard_are_disjoint_and_exhaustive():
    base = json.loads(CE.DEFAULT_DESIGN_PATH.read_text())
    clean = [u for u in base["execution_units"] if u["stage"] == "clean"]
    sets = PC.split_sets(clean, 3)
    assert [len(s) for s in sets] == [13, 14, 13] and sum(map(len, sets)) == 40
    all_ids = []
    for s in sets:
        odd, even = PC.shard_units(s, "odd", None), PC.shard_units(s, "even", None)
        assert all(int(u["execution_rank"]) % 2 == 1 for u in odd) and all(int(u["execution_rank"]) % 2 == 0 for u in even)
        assert len(odd) + len(even) == len(s)
        all_ids += [u["block_id"] for u in odd + even]
    assert len(all_ids) == 40 == len(set(all_ids))
    assert len(PC.shard_units(sets[0], "odd", 2)) == 2


def test_prepare_writes_bound_shards_and_launchers(tmp_path):
    streams = PC.prepare(plan_root=tmp_path, n_sets=3, shards=["odd", "even"], units_per_shard=2, condition="G0_CLEAN",
                         first_slot=1, cores=[10, 11, 12, 13, 14, 15], stagger_minutes=7, approval_text="t")
    assert len(streams) == 6 and [s.slot for s in streams] == [1, 2, 3, 4, 5, 6]
    for s in streams:
        d = EE.load_design_v2(Path(s.design_path), expected_sha256=s.design_sha256)
        assert len(d.units) == 2 and all(u.condition_id == "G0_CLEAN" and u.guidance_policy_id == "LEGACY_EFD_V2" for u in d.units)
        assert all(u.unit_id.startswith("G0_CLEAN__") for u in d.units)
        a = json.loads(Path(s.approval_path).read_text())
        assert a["design_sha256"] == d.sha256 and a["stages"]["clean"]["unit_ids_sha256"] == CE.unit_ids_sha256(d.units)
        assert a["stages"]["clean"]["hard_ceiling_usd"] == s.hard_ceiling_usd > 0
    sup = PC.write_launchers(streams, plan_root=tmp_path, mode="dry", env_file=None)
    body = sup.read_text()
    assert body.count("setsid nohup bash") == 6 and body.count("sleep 420") == 5
    s1 = Path(streams[0].design_path).parent / "stream_dry.sh"
    t = s1.read_text()
    assert "taskset -c 10" in t and "--parallel-slot 1" in t and "--runtime-root" in t and "--dry-run" in t and "--approval" not in t
    live = PC.write_launchers(streams, plan_root=tmp_path, mode="live", env_file=Path("/x/env"))
    t2 = (Path(streams[0].design_path).parent / "stream_live.sh").read_text()
    assert ". /x/env" in t2 and "MHGUARD_EFD_V2_LIVE=1" in t2 and "--approval" in t2 and "OPENAI_API_KEY" in t2 and "echo $OPENAI" not in t2
    # blocks are disjoint across the six streams
    ids = [u["block_id"] for s in streams for u in json.loads(Path(s.design_path).read_text())["execution_units"]]
    assert len(ids) == len(set(ids)) == 12


def test_shard_design_refuses_tampering(tmp_path):
    streams = PC.prepare(plan_root=tmp_path, n_sets=1, shards=["odd"], units_per_shard=3, condition="G1_CLEAN",
                         first_slot=1, cores=[10], stagger_minutes=7, approval_text="t")
    raw = json.loads(Path(streams[0].design_path).read_text())
    # (a) parity rule violated
    bad = dict(raw); bad["shard"] = dict(raw["shard"], rule="even")
    p = tmp_path / "bad1.json"; p.write_text(json.dumps(bad))
    with pytest.raises(EE.EvidenceExperimentRefused):
        EE.load_design_v2(p)
    # (b) a unit's plan altered
    bad = json.loads(json.dumps(raw)); bad["execution_units"][0]["episode_plan"]["schedule_seed"] = 99
    p = tmp_path / "bad2.json"; p.write_text(json.dumps(bad))
    with pytest.raises(EE.EvidenceExperimentRefused):
        EE.load_design_v2(p)
    # (c) subset without shard declaration
    bad = json.loads(json.dumps(raw)); bad.pop("shard")
    p = tmp_path / "bad3.json"; p.write_text(json.dumps(bad))
    with pytest.raises(EE.EvidenceExperimentRefused):
        EE.load_design_v2(p)
    # the full 40-unit G1 packet still loads
    assert len(EE.load_design_v2().units) == 40


def test_preflight_flags_port_and_container_conflicts(tmp_path):
    streams = PC.prepare(plan_root=tmp_path, n_sets=1, shards=["odd", "even"], units_per_shard=1, condition="G0_CLEAN",
                         first_slot=1, cores=[10, 11], stagger_minutes=7, approval_text="t",
                         runtime_roots=[CLONE, CLONE])
    kw = EE.slot_spec_kwargs(1, 0)
    rep = PC.preflight(streams, mode="dry", env_file=None, ports_fn=lambda: {kw["pg_host_port"]},
                       containers_fn=lambda prefix: ["mhge2t5-postgres_db-1"] if prefix == "mhge2t" else [])
    assert not rep["ok"]
    assert any("ports in use" in p for p in rep["problems"]) and any("stale containers" in p for p in rep["problems"])
    rep2 = PC.preflight(streams, mode="dry", env_file=None, ports_fn=lambda: set(), containers_fn=lambda prefix: [])
    assert rep2["ok"], rep2["problems"]
    rep3 = PC.preflight(streams, mode="live", env_file=Path("/nonexistent/env"), ports_fn=lambda: set(), containers_fn=lambda prefix: [])
    assert any("env file missing" in p for p in rep3["problems"])


def test_slot_ports_outside_ephemeral_range_and_preflight_flags_it(tmp_path):
    lo, hi = PC.ephemeral_range()
    for slot in range(0, 7):
        kw = EE.slot_spec_kwargs(slot, 0)
        assert not (lo <= kw["pg_host_port"] <= hi), (slot, kw)
    streams = PC.prepare(plan_root=tmp_path, n_sets=1, shards=["odd"], units_per_shard=1, condition="G0_CLEAN",
                         first_slot=1, cores=[10], stagger_minutes=1, approval_text="t", runtime_roots=[CLONE])
    rep = PC.preflight(streams, mode="dry", env_file=None, ports_fn=lambda: set(), containers_fn=lambda p: [],
                       ephemeral_fn=lambda: (25000, 26000))
    assert any("ephemeral" in p for p in rep["problems"])


def test_live_launcher_has_resume_passes_and_dry_has_none(tmp_path):
    streams = PC.prepare(plan_root=tmp_path, n_sets=1, shards=["odd"], units_per_shard=1, condition="G0_CLEAN",
                         first_slot=1, cores=[10], stagger_minutes=1, approval_text="t")
    PC.write_launchers(streams, plan_root=tmp_path, mode="live", env_file=Path("/x/env"))
    PC.write_launchers(streams, plan_root=tmp_path, mode="dry", env_file=None)
    live = (Path(streams[0].design_path).parent / "stream_live.sh").read_text()
    dry = (Path(streams[0].design_path).parent / "stream_dry.sh").read_text()
    assert live.count("--resume") == 1 and "resume pass" in live and "for pass in 1 2" in live
    assert "--resume" not in dry
    assert "bash -n" or True
    import subprocess
    assert subprocess.run(["bash", "-n", str(Path(streams[0].design_path).parent / "stream_live.sh")]).returncode == 0


def test_resume_disposition_v2_reattempts_pre_provider_lifecycle_failures():
    EE.activate()
    lifecycle = {"status": "FAILED", "provider_requests": 0,
                 "failure": {"type": "LifecycleError", "detail": "DBEnvironment construction failed: CalledProcessError: compose up"}}
    assert CE.resume_disposition(lifecycle) == ("NEW_ATTEMPT", "INFRASTRUCTURE_LIFECYCLE_BEFORE_ANY_PROVIDER_CALL")
    assert CE.resume_disposition(dict(lifecycle, provider_requests=3))[0] == "SKIP"
    assert CE.resume_disposition({"status": "COMPLETED"}) == ("SKIP", "ALREADY_COMPLETED")
    assert CE.resume_disposition({"status": "FAILED", "failure": {"type": "BudgetCeilingExceeded"}})[0] == "NEW_ATTEMPT"
    EE.activate()   # idempotent: no wrapper stacking
    assert CE.resume_disposition._v1.__name__ == "resume_disposition"
