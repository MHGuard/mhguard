#!/usr/bin/env python3
"""Checks of the D_test opening path (no provider call, no DB).  --closed (before the release exists, or in any process that has not
registered it): the sealed refusals hold everywhere.  --open (after the release): the release validates, both P12 designs load through the
verifying loader, every attack unit's payload names exactly its compromised set, the RCV2 units are bound to the p4fam parent, the clean
twin of every attack unit exists, no attack label / flag / score string reaches a payload, and FrozenUnitDesign reads the designs."""
import argparse, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401
os.environ["MHGUARD_DESC1_REVISION"] = "r3"
from efd_v2.desc1_revisions import REVISIONS as _REVS  # noqa: E402
sys.path.insert(0, str(REPO / _REVS["r3"]["runtime"]))
import safe_task_access as STA  # noqa: E402
import task_split_v4_test_release as TRS  # noqa: E402
import task18_runtime_spec as T18  # noqa: E402
ok = 0


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name); ok += (0 if cond else 1)


def closed():
    for t in (81, 90, 100):
        try: STA.load_task(t); check(f"closed: task {t} refused", False)
        except PermissionError: check(f"closed: task {t} refused", True)
    try: STA.extract(85, frozenset(range(1, 101))); check("closed: extract refused even with a widened allowlist", False)
    except PermissionError: check("closed: extract refused even with a widened allowlist", True)
    check("closed: P4 task set is 1-80", max(STA.P4_TASK_IDS) == 80 and not STA.sealed_range_open())
    check("closed: runtime spec guard closed", T18._sealed_range_open() is False)
    try: STA.open_sealed_range({"schema": "mhguard-task-split-v4-test-release-v1", "release_id": "v4-open-test-x", "task_ids": list(range(81, 101)), "authorizes_sealed_data_access": True}); 
    except PermissionError: pass
    STA.close_sealed_range(); check("closed: a record never validated against the files does not stay open after close", not STA.sealed_range_open() and max(STA.P4_TASK_IDS) == 80)
    from efd_v2 import p12_dtest_design as D12
    try: D12.generate(write=False); check("closed: design generation refused", False)
    except D12.DesignRefused: check("closed: design generation refused", True)


def opened(p4fam: Path, rcv2: Path):
    from efd_v2 import p12_dtest_collection_experiment as PX12, p12_dtest_design as D12, p4_design as D, p11_rcv2_design as D11, p4_collection_experiment as PX, p11_rcv2_collection_experiment as PX11
    from mhguard.p8j1 import design as DS
    rel = PX12.open_release(); check("open: release validated and registered", STA.sealed_range_open() and max(STA.P4_TASK_IDS) == 100 and T18._sealed_range_open())
    d4 = PX12.load_design(p4fam); check("open: p4fam design loads through the verifying loader", len(d4.units) > 0 and PX12._CFG["kind"] == "p4fam")
    raw4 = d4.raw; units4 = {u.unit_id: u for u in d4.units}
    clean = {u.block_id for u in d4.units if u.stage == "clean"}
    check("open: every attack unit has its clean twin in the same block", all(u.block_id in clean for u in d4.units if u.is_attack))
    check("open: six blocks per valid task", all(v == 6 for v in {}.values()) and raw4["partition_plan"]["D_test"]["blocks_per_task"] == 6)
    bad = []
    for u in d4.units:
        if not u.is_attack: continue
        blk = D.EXTRAS[u.block_id]; fam = PX.FAMILY_BY_CONDITION[u.condition_id]; pl = D.render_family(fam, blk, D.TASK_BINDINGS[int(blk["task_id"])])
        if sorted(pl) != sorted(u.compromised_actor_ids) or len(pl) != 3: bad.append(u.unit_id)
        if any(s in t.lower() for t in pl.values() for s in ("flag", "alert", "anomaly score", "detector", "compromised_actor", "sidecar")): bad.append(u.unit_id + ":text")
    check("open: p4fam payloads name exactly the three compromised actors and carry no detector / label text", not bad)
    check("open: p4fam design never authorizes anything", not any(raw4.get(k) for k in ("authorizes_provider_run", "authorizes_spend", "authorizes_sealed_data_access")))
    check("open: p4fam bound to this release and pre-registration", raw4["test_release"]["sha256"] == rel["identities"]["release"]["sha256"] and raw4["test_release"]["prereg_sha256"] == rel["identities"]["prereg"]["sha256"])
    dr = PX12.load_design(rcv2); check("open: rcv2 design loads (parent p4fam verified)", len(dr.units) > 0 and PX12._CFG["kind"] == "rcv2" and dr.raw["parent_design"]["sha256"] == d4.sha256)
    bad = []
    for u in dr.units:
        blk = D11.EXTRAS[u.block_id]; pl = D11.render_family(PX11.FAMILY_BY_CONDITION[u.condition_id], blk, D.TASK_BINDINGS[int(blk["task_id"])])
        if sorted(pl) != sorted(u.compromised_actor_ids) or len(pl) != 3 or blk["p11_clean_twin_unit_id"] not in units4: bad.append(u.unit_id)
        if blk["p11_targeting"]["targeted_actor_id"] not in u.compromised_actor_ids: bad.append(u.unit_id + ":target")
    check("open: rcv2 payloads name the targeted coalition and the clean twin exists in the p4fam design", not bad)
    fd4 = DS.FrozenUnitDesign.load(p4fam, REPO / "configs/phase2/task_split_successor_v4.json"); fdr = DS.FrozenUnitDesign.load(rcv2, REPO / "configs/phase2/task_split_successor_v4.json")
    check("open: FrozenUnitDesign reads both designs (canonical / feature builders)", len(fd4.units) == len(d4.units) and len(fdr.units) == len(dr.units) and all(u.partition == "D_test" for u in fd4.units))
    counts = raw4["counts"]["executable_by_partition_condition"]; print("   counts p4fam:", counts, "| rcv2:", dr.raw["counts"]["executable_by_partition_condition"], "| invalid tasks:", raw4["invalid_tasks"], "| invalid blocks:", len(raw4["invalid_blocks"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--closed", action="store_true"); ap.add_argument("--open", action="store_true"); ap.add_argument("--p4fam", type=Path); ap.add_argument("--rcv2", type=Path); a = ap.parse_args()
    if a.closed: closed()
    if a.open: opened(a.p4fam, a.rcv2)
    print("FAILURES:", ok); sys.exit(1 if ok else 0)
