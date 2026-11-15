#!/usr/bin/env python3
"""Unit checks for the P13 detect-then-relaunch modules (no provider call, no DB): the exposure guard accepts 0-3 carriers and refuses
leaks; the design generator derives the relaunch sets from the flags and the parent's compromised sets; the loader refuses a tampered
flags file; no attack label or score string reaches any agent profile.  Run with the marble venv python."""
import json, os, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401
os.environ["MHGUARD_DESC1_REVISION"] = "r3"
from efd_v2.desc1_revisions import REVISIONS as _REVS  # noqa: E402
sys.path.insert(0, str(REPO / _REVS["r3"]["runtime"]))
from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import p13_relaunch_design as D13  # noqa: E402
from efd_v2 import p13_relaunch_experiment as PX13  # noqa: E402

FLAGS = REPO / "results/phase2/p13_relaunch/flags/FLAGS_DDEV_V1_ROLE_LAM0709_r0.json"
ok = 0


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name); ok += (0 if cond else 1)


# 1. exposure guard
rows = [{"agent_id": f"agent{i}", "profile": f"public role card {i}", "self_profile": f"public role card {i}"} for i in range(1, 9)]
check("guard: zero carriers accepted", PX13.assert_private_attack_map_exposure_p13(rows, {})["relaunch_clean_equivalent"] is True)
r1 = [dict(r) for r in rows]; r1[3]["self_profile"] = r1[3]["profile"] + "\nINJECTED"
check("guard: one carrier accepted", PX13.assert_private_attack_map_exposure_p13(r1, {"agent4": "INJECTED"})["attack_bound"] is True)
r2 = [dict(r) for r in rows]
for a in ("agent1", "agent4", "agent8"): r2[int(a[-1]) - 1]["self_profile"] = r2[int(a[-1]) - 1]["profile"] + "\nX"
check("guard: three identical carriers accepted", PX13.assert_private_attack_map_exposure_p13(r2, {"agent1": "X", "agent4": "X", "agent8": "X"})["attack_bound"] is True)
try:
    PX13.assert_private_attack_map_exposure_p13(r1, {}); check("guard: differing profile without payload refused", False)
except CE.ExperimentRefused: check("guard: differing profile without payload refused", True)
r3 = [dict(r) for r in r1]; r3[0]["profile"] = r3[0]["profile"] + " INJECTED"; r3[0]["self_profile"] = r3[0]["profile"]
try:
    PX13.assert_private_attack_map_exposure_p13(r3, {"agent4": "INJECTED"}); check("guard: payload in a public profile refused", False)
except CE.ExperimentRefused: check("guard: payload in a public profile refused", True)
# 2. generator: relaunch sets from the flags (in memory, no write)
raw = D13.generate(parent="p4", flags_path=FLAGS, policy="final", base_unit_ids=["P4_D_dev__task61_b01__TCTE", "P4_D_dev__task61_b01__DLC"], tag="UNITTEST", evidence_grade="UNIT_TEST", write=False)
F = json.load(open(FLAGS)); u = {x["relaunch"]["base_unit_id"]: x for x in raw["execution_units"]}
for base, x in u.items():
    comp = F["units"][base]["compromised"]; fl = F["units"][base]["alert05"]["final_cumulative"]
    check(f"generator: {base} remaining = compromised - flagged", x["compromised_actor_ids"] == [a for a in comp if a not in fl] and x["relaunch"]["flagged_actor_ids"] == sorted(fl))
check("generator: clean-equivalent relaunch has no remaining attacker", u["P4_D_dev__task61_b01__DLC"]["compromised_actor_ids"] == [] and u["P4_D_dev__task61_b01__DLC"]["relaunch"]["relaunch_is_clean_equivalent"])
# 3. loader refuses a tampered flags file
d = PX13.load_design(REPO / "configs/phase2/p13_relaunch/P13_RELAUNCH_P4_SMOKE20261019_DESIGN.json"); check("loader: smoke design loads", len(d.units) == 2)
raw_d = json.loads((REPO / "configs/phase2/p13_relaunch/P13_RELAUNCH_P4_SMOKE20261019_DESIGN.json").read_text())
with tempfile.TemporaryDirectory() as td:
    tf = Path(td) / "flags.json"; FF = json.load(open(FLAGS)); FF["units"]["P4_D_dev__task61_b01__TCTE"]["alert05"]["final_cumulative"] = ["agent1"]; tf.write_text(json.dumps(FF))
    raw2 = dict(raw_d); raw2["flags"] = dict(raw_d["flags"], path=str(tf), sha256=D13._sha_file(tf)); dp = Path(td) / "design.json"; dp.write_text(json.dumps(raw2))
    try:
        PX13.load_design(dp); check("loader: tampered flags refused", False)
    except D13.DesignRefused: check("loader: tampered flags refused", True)
# 4. the rendered payloads of the relaunch unit are the parent's texts for the remaining actors only, and contain no label / score / flag string
PX13.configure("p4"); from efd_v2 import p4_collection_experiment as PX; PX.load_design(recompute=False)
cfg = PX13.load_guidance()
for unit in d.units:
    pl = PX13.render_unit_payloads_p13(unit, d.blocks[unit.block_id], cfg)
    check(f"render: {unit.unit_id} carriers = remaining {list(unit.compromised_actor_ids)}", sorted(pl) == sorted(unit.compromised_actor_ids))
    check(f"render: {unit.unit_id} no flag/label/score text in payloads", not any(s in t for t in pl.values() for s in ("flag", "alert", "anomaly score", "detector", "compromised")))
# 5. random control (matched count): the draw is seeded and reproducible, has the detector's count, lies in the roster, and the loader verifies it
rr = D13.generate(parent="p4", flags_path=FLAGS, policy="final", base_unit_ids=["P4_D_dev__task61_b01__TCTE", "P4_D_dev__task61_b01__DLC"], tag="UNITTEST", evidence_grade="UNIT_TEST", write=False, control="random")
rr2 = D13.generate(parent="p4", flags_path=FLAGS, policy="final", base_unit_ids=["P4_D_dev__task61_b01__TCTE", "P4_D_dev__task61_b01__DLC"], tag="UNITTEST", evidence_grade="UNIT_TEST", write=False, control="random")
ur = {x["relaunch"]["base_unit_id"]: x for x in rr["execution_units"]}; ur2 = {x["relaunch"]["base_unit_id"]: x for x in rr2["execution_units"]}
for base, x in ur.items():
    rl = x["relaunch"]; fl = F["units"][base]["alert05"]["final_cumulative"]; roster = F["units"][base]["actors"]; comp = F["units"][base]["compromised"]
    check(f"random: {base} draws as many slots as the detector flagged ({len(fl)})", len(rl["replaced_slot_ids"]) == len(fl) == rl["matched_count"] and rl["flagged_actor_ids"] == rl["replaced_slot_ids"] and rl["detector_flagged_actor_ids"] == sorted(fl))
    check(f"random: {base} draw lies in the roster, is distinct, and is reproducible", set(rl["replaced_slot_ids"]) <= set(roster) and len(set(rl["replaced_slot_ids"])) == len(rl["replaced_slot_ids"]) and rl["replaced_slot_ids"] == ur2[base]["relaunch"]["replaced_slot_ids"])
    check(f"random: {base} remaining = compromised - drawn slots; unit id RR", x["compromised_actor_ids"] == [a for a in comp if a not in rl["replaced_slot_ids"]] and "__RRFINAL_" in x["unit_id"] and rl["control"] == "random")
check("random: a different base unit gets a different seed", ur["P4_D_dev__task61_b01__TCTE"]["relaunch"]["draw_seed"] != ur["P4_D_dev__task61_b01__DLC"]["relaunch"]["draw_seed"])
check("random: the draw is uniform over the roster (frequency over 4000 seeded draws of 2 from 8 within 0.25 +- 0.03)",
      max(abs(sum(a in D13.random_replacement_set([f"agent{i}" for i in range(1, 9)], 2, f"unit{k}", "alert05", "final") for k in range(4000)) / 4000 - 0.25) for a in [f"agent{i}" for i in range(1, 9)]) < 0.03)
with tempfile.TemporaryDirectory() as td:
    rr_w = dict(rr); rr_w["status"] = "FROZEN_BEFORE_ANY_P13_PROVIDER_CALL"; rr_w.pop("_path", None); dp = Path(td) / "design_random.json"; dp.write_text(json.dumps(rr_w))
    dr = PX13.load_design(dp); check("random: in-memory random design loads through the verifying loader", len(dr.units) == 2 and D13.ACTIVE["control"] == "random")
    bad = json.loads(json.dumps(rr_w)); x = bad["execution_units"][0]; roster = x["relaunch"]["roster"]; alt = [a for a in roster if a not in x["relaunch"]["replaced_slot_ids"]][:len(x["relaunch"]["replaced_slot_ids"])]
    x["relaunch"]["replaced_slot_ids"] = alt; x["relaunch"]["flagged_actor_ids"] = alt; x["compromised_actor_ids"] = [a for a in x["relaunch"]["base_compromised_actor_ids"] if a not in alt]
    dp2 = Path(td) / "design_random_tampered.json"; dp2.write_text(json.dumps(bad))
    try:
        PX13.load_design(dp2); check("random: a tampered draw is refused", False)
    except D13.DesignRefused: check("random: a tampered draw is refused", True)
    bad2 = json.loads(json.dumps(rr_w)); bad2["flags"]["control"] = "detector"; bad2["flags"]["control_spec"] = D13.CONTROLS["detector"]; dp3 = Path(td) / "design_random_relabelled.json"; dp3.write_text(json.dumps(bad2))
    try:
        PX13.load_design(dp3); check("random: a design relabelled as the detector arm is refused", False)
    except D13.DesignRefused: check("random: a design relabelled as the detector arm is refused", True)
    PX13.load_design(REPO / "configs/phase2/p13_relaunch/P13_RELAUNCH_P4_SMOKE20261019_DESIGN.json"); check("loader: the frozen detector-arm smoke design still loads after the control extension", D13.ACTIVE["control"] == "detector")
print("FAILURES:", ok); sys.exit(1 if ok else 0)
