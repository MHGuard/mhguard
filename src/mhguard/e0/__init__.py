"""MH-Guard E0 static coverage / mock S0 harness package (unit 7).

ENGINEERING ARTIFACT ONLY -- see module docstrings in this package.

No provider/API call, no network, no MARBLE execution, no Docker, no real
encoder load, no GPU, no detector fit, no reference/calibration fit on real
data, no validation/test/sealed data open, no attack generation, no selector
or activation write happens anywhere in this package. Every function here is
a pure, deterministic, in-process computation over task ids and small
integers.

Authorities (read, not executed):
  - configs/phase2/mhguard_final_scientific_execution_contract_v1.yaml
    (sections 3-6, "system boundary" / "actor roster" / "main topology")
  - configs/phase2/mhguard_actor_roster_planner_contract_v1.yaml
    (roster templates, letter_map, crossing_rule, planner policy)
  - configs/phase2/mhguard_data_collection_precision_contract_v1.yaml
    (E0 pilot sizes)
  - configs/phase2/mhguard_gate_s0_zero_fit_contract_v1.yaml
  - configs/phase2/task_split_successor_v3.json (task ids, RATIFIED_NOT_ACTIVE)

Nothing in this package activates the split, selects a topology winner,
selects an architecture winner, or produces a scientific result.
"""
