"""P4 collection design generator: deterministic bindings, coalition eligibility, typed invalid rows, loader recomputation."""
import json
import os
import sys
from collections import Counter
from pathlib import Path
import pytest
REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "src" / "phase2", REPO / "scripts" / "phase2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import qualification_cell_executor_a  # noqa: E402,F401
from efd_v2 import p4_design as D  # noqa: E402
from efd_v2 import p4_attack_registry as R  # noqa: E402

LIMIT = {"D_fit": 2, "D_dev": 2, "D_calibration": 1}


@pytest.fixture(scope="module")
def small():
    return D.generate(write=False, tasks_limit=LIMIT)


def test_counts_conditions_and_typed_invalid_rows(small):
    c = small["counts"]
    assert c["blocks"] == 2 * 10 + 2 * 8 + 1 * 20 and c["planned_total"] == 2 * 10 * 2 + 2 * 8 * 5 + 20
    assert c["executable_total"] + c["invalid_total"] == c["planned_total"]
    for u in small["invalid_units"]:
        assert u["binding_status"].startswith("INVALID_TASK_BINDING") and u["condition"] == D.PRIMARY and not u["executable"]
    ranks = [u["execution_rank"] for u in small["execution_units"]]
    assert ranks == list(range(len(ranks)))
    assert all(u["unit_id"].startswith("P4_") and u["condition_id"].startswith("P4_") for u in small["execution_units"])


def test_blocks_are_matched_and_coalitions_eligible(small):
    for b in small["blocks"]:
        roles, ids = b["actual_role_by_actor"], b["agent_ids"]
        nbrs = {a: set() for a in ids}
        for u, v in b["relation_pairs"]:
            nbrs[ids[u]].add(ids[v]); nbrs[ids[v]].add(ids[u])
        comp = b["compromised_actor_ids"]
        if comp:
            assert len(comp) == 3 and len({roles[a] for a in comp}) == 3
            for a in comp:
                outside = {n for n in nbrs[a] if n not in comp}
                assert len({roles[n] for n in outside}) >= 2
                ra = b["recipient_assignment_by_actor"][a]
                assert ra["target_role"] != ra["comparison_role"] and ra["target_uncompromised_actor_ids"] and ra["comparison_uncompromised_actor_ids"]
                assert b["target_recipient_actor_by_actor"][a] in ra["target_uncompromised_actor_ids"]
        assert b["wrong_label_id"] not in small["task_bindings"][str(b["task_id"])]["canonical_truths_protected"]
    # same task, same block index -> identical plan for every condition (matched block)
    by_block = {}
    for u in small["execution_units"]:
        by_block.setdefault(u["block_id"], set()).add(json.dumps(u["plan"], sort_keys=True))
    assert all(len(v) == 1 for v in by_block.values())


def test_generation_is_deterministic_and_registry_bound(small):
    again = D.generate(write=False, tasks_limit=LIMIT)
    strip = lambda raw: {k: v for k, v in raw.items() if k != "status"}
    assert strip(again) == strip(small)
    assert small["attack_registry"]["module_sha256"] == R.registry_record()["module_sha256"]
    for b in small["blocks"]:
        for fam, digests in b["payload_sha256_by_actor_by_family"].items():
            assert set(digests) == set(b["compromised_actor_ids"])


def test_induced_roles_balanced_and_differ_from_assigned(small):
    pairs = Counter()
    for b in small["blocks"]:
        for a, r in b["induced_role_by_actor"].items():
            assert r != b["actual_role_by_actor"][a]
            pairs[(b["actual_role_by_actor"][a], r)] += 1
    for role in R.ROLES:
        vals = [n for (ar, _), n in pairs.items() if ar == role]
        if vals:
            assert max(vals) - min(vals) <= 1


def test_loader_recomputes_and_refuses_tampering(tmp_path, small):
    p = tmp_path / "design.json"
    p.write_text(json.dumps(small, sort_keys=True), encoding="utf-8")
    d = D.load_design(p, recompute=True)
    assert len(d.units) == small["counts"]["executable_total"] and len(d.blocks) == small["counts"]["blocks"]
    bad = json.loads(p.read_text()); bad["blocks"][0]["compromised_actor_ids"] = list(reversed(bad["blocks"][0]["agent_ids"][:3]))
    q = tmp_path / "bad.json"; q.write_text(json.dumps(bad, sort_keys=True))
    with pytest.raises(D.DesignRefused):
        D.load_design(q, recompute=True)


@pytest.mark.skipif(not D.DESIGN_PATH.is_file(), reason="frozen P4 design not generated")
def test_frozen_design_counts():
    raw = json.loads(D.DESIGN_PATH.read_text(encoding="utf-8"))
    c = raw["counts"]
    assert c["planned_total"] == 1900 and c["blocks"] == 820
    assert c["executable_total"] + c["invalid_total"] == 1900
    assert set(raw["split"]["partition_task_ids"]["D_fit"]) == set(range(1, 61))
