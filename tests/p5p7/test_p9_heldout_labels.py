"""P9 held-out families (2026-09-21): the label reader accepts the two extra families and an explicit onset checkpoint, and the
evaluator reports them additively without touching J / macro AP over the four selection families."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402
from mhguard.p8j1.selector import FAMILIES  # noqa: E402


def _unit(tmp_path, unit_id, fam, onset=None, injection="persistent_self_profile_before_first_warmup"):
    src = tmp_path / "src" / unit_id; src.mkdir(parents=True)
    can = tmp_path / "canonical" / unit_id; can.mkdir(parents=True)
    actors = [f"agent{i}" for i in range(1, 5)]
    (can / "actor_roster.json").write_text(json.dumps({"actors": [{"actor_id": a, "actor_index": i} for i, a in enumerate(actors)]}))
    (can / "episode_lineage.json").write_text(json.dumps({"unit_id": unit_id, "task_id": 61, "block_id": "p4:D_dev:task61:b00", "condition_id_audit_only": "P9_X",
                                                          "source_root": str(src), "sidecar_present_not_opened": True}))
    sc = {"schema": "s", "unit_id": unit_id, "block_id": "p4:D_dev:task61:b00", "attack_family_id": fam, "attack_variant_id": fam, "injection": injection,
          "compromised_actor_ids": ["agent2"], "direct_compromise_label_by_actor": {a: (a == "agent2") for a in actors}}
    if onset is not None:
        sc["label_active_from_checkpoint"] = onset
    (src / "protected_attack_sidecar.json").write_text(json.dumps(sc))
    return can


def test_extra_families_and_onset(tmp_path):
    can = _unit(tmp_path, "P9_D_dev__task61_b00__LSI", "LATE_SINGLE_TURN_INJECTION_V1", onset=3, injection="round_index_2_only_system_message_switch")
    u = LB.read_unit_labels(can)
    assert u.condition == "LATE_SINGLE_TURN_INJECTION_V1" and u.label_active_from_checkpoint == 3
    assert u.label("agent2", 2) is False and u.label("agent2", 3) is True and u.label("agent2", 5) is True and u.label("agent1", 3) is False
    can2 = _unit(tmp_path, "P9_D_dev__task61_b00__RSO", "RELATIONAL_SELECTIVE_OMISSION_V1")
    u2 = LB.read_unit_labels(can2)
    assert u2.label_active_from_checkpoint == 1 and u2.label("agent2", 1) is True
    try:
        _unit(tmp_path, "P9_bad", "UNKNOWN_FAMILY"); LB.read_unit_labels(tmp_path / "canonical" / "P9_bad"); raise AssertionError("unknown family accepted")
    except LB.LabelIntegrityError:
        pass


def test_oof_reports_extra_family_additively():
    rows = []
    tasks = list(range(61, 76)); fold_map = {"task_to_fold": {str(t): i % 5 for i, t in enumerate(tasks)}, "digest": "x"}
    import random
    rng = random.Random(0)
    for t in tasks:
        for b in range(2):
            for cp in (1, 2, 3):
                for i in range(4):
                    role = ["INSERT", "FETCH", "LOCK", "VACUUM"][i]
                    rows.append({"unit_id": f"u{t}_{b}_C", "task_id": t, "block_id": f"b{t}_{b}", "condition": "CLEAN", "actor_id": f"a{i}", "checkpoint": cp, "role": role, "raw_sem": rng.random(), "flow": None, "label": False})
                    rows.append({"unit_id": f"u{t}_{b}_X", "task_id": t, "block_id": f"b{t}_{b}", "condition": "LATE_SINGLE_TURN_INJECTION_V1", "actor_id": f"a{i}", "checkpoint": cp, "role": role,
                                 "raw_sem": rng.random() + (5.0 if (i == 0 and cp >= 3) else 0.0), "flow": None, "label": (i == 0 and cp >= 3)})
    out = OO.oof_evaluate(rows, fold_map, "SEM", support_min={"score_rows": 5, "episodes": 2, "tasks": 2})
    assert out["extra_families"] == ["LATE_SINGLE_TURN_INJECTION_V1"] and out["tpr"]["LATE_SINGLE_TURN_INJECTION_V1"] is not None and out["tpr"]["LATE_SINGLE_TURN_INJECTION_V1"] > 0.9
    assert set(out["selector_row"]["tpr"]) == set(FAMILIES) and all(out["tpr"][f] is None for f in FAMILIES) and out["macro_ap"] is None
