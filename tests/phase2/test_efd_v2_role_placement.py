"""No API / Docker: placement, schedule, task boundary and plan identity."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))

from efd_v2 import pilot as P
import fasttrack_p0_contract as F
import safe_task_access as S

SWAP = (0, 5, 2, 3, 4, 1, 6, 7)


def test_legacy_resolution_unchanged_for_all_original_cells():
    contract = F.load_machine_contract(REPO)
    for task in (1, 3, 6, 7, 16, 18, 21, 26, 28, 33):
        for assignment in (0, 1):
            for schedule in (0, 1):
                plan = P.EpisodePlan(task, schedule, assignment)
                expected = F.resolve_structural_environment(
                    contract, structural_environment_id=P.STRUCTURAL_ENVIRONMENT_ID,
                    task_id=task, role_node_assignment_id=assignment, schedule_seed=schedule)
                assert P.resolve_environment(plan) == expected
                assert plan.label == f"task{task:02d}_s{schedule}_a{assignment}_d0"


@pytest.mark.parametrize("schedule", [0, 1])
def test_roles_and_slots_move_together_without_moving_edges(schedule):
    legacy = P.resolve_environment(P.EpisodePlan(1, schedule_seed=schedule))
    placed = P.resolve_environment(P.EpisodePlan(
        1, schedule_seed=schedule, role_node_permutation=SWAP))
    assert placed.relation_pairs == legacy.relation_pairs
    assert placed.topology_hash == legacy.topology_hash
    assert Counter(placed.node_roles) == Counter(legacy.node_roles)
    assert dict(zip(placed.actor_slot_ids, placed.node_roles)) == dict(
        zip(legacy.actor_slot_ids, legacy.node_roles))
    base = P.resolve_environment(P.EpisodePlan(1))
    order = legacy.derivation['schedule'].get('permutation', list(range(8)))
    for position, base_node in enumerate(order):
        assert placed.node_roles[position] == base.node_roles[SWAP[base_node]]
        assert placed.actor_slot_ids[position] == base.actor_slot_ids[SWAP[base_node]]
    sender = placed.agent_ids[order.index(0)]
    row = next(r for r in P.placement_support(placed) if r['sender_id'] == sender)
    assert len(row['same_role_target_groups']['VACUUM']) == 2
    assert row['distinct_receiver_roles'] == 2


@pytest.mark.parametrize("permutation", [
    [0]*8, list(range(7)), list(range(1, 9)), [False, 1, 2, 3, 4, 5, 6, 7],
    ['0', 1, 2, 3, 4, 5, 6, 7],
])
def test_bad_permutation_rejected_before_resolution(permutation):
    with pytest.raises(ValueError, match='0..7'):
        P.EpisodePlan(1, role_node_permutation=permutation)


def test_plan_identity_distinguishes_placement_order_and_policy():
    a = P.EpisodePlan(1)
    b = P.EpisodePlan(1, role_node_permutation=SWAP)
    assert a.label != b.label
    comm = P.DEFAULT_COMMUNICATION
    assert len({P.episode_plan_sha256(plans, c) for plans, c in (
        ([a], comm), ([b], comm), ([a, b], comm), ([b, a], comm),
        ([b], {**comm, 'note_max_tokens': 256}))}) == 5


def test_ordered_plan_roundtrip_and_conflicting_overrides(tmp_path):
    import run_efd_v2_pilot as D
    expected = [P.EpisodePlan(1, role_node_permutation=SWAP), P.EpisodePlan(3)]
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps({'schema': 'efd-v2-episode-plan-v1',
                                'episodes': [asdict(p) for p in expected]}))
    args = SimpleNamespace(episode_plan=str(path), tasks=None, draws=None,
                           schedule_seed=None, assignment=None, max_iterations=None,
                           role_node_permutation=None)
    assert D._plans(args) == expected
    args.schedule_seed = 0
    with pytest.raises(ValueError, match='overrides'):
        D._plans(args)
    args.schedule_seed = None
    path.write_text(json.dumps({'schema': 'efd-v2-episode-plan-v1',
                                'episodes': [asdict(expected[0])] * 2}))
    with pytest.raises(ValueError, match='duplicate'):
        D._plans(args)


def test_new_task_allowlist_is_exactly_the_single_cause_dfit_plan():
    split = json.loads((REPO / 'configs/phase2/task_split_successor_v4.json').read_text())
    new = {30, 50, 32, 24, 47, 48, 9, 31, 38, 12}
    assert S.EFD_RELATION_TASK_IDS == new
    assert new <= set(split['partition']['D_fit'])
    for task in new:
        extract = S.extract(task)
        assert len(extract['root_causes']) == len(extract['anomalies']) == 1
        assert extract['number_of_labels_pred'] == 2
    for task in (2, 55, 57, 61, 80, 81, 100):
        with pytest.raises(PermissionError):
            S.load_task(task)


def test_file_communication_is_consumed_and_frozen_override_refused(tmp_path, capsys):
    import run_efd_v2_pilot as D
    plans = [P.EpisodePlan(1, role_node_permutation=SWAP)]
    comm = {**P.DEFAULT_COMMUNICATION, 'note_max_tokens': 256}
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps({'schema': 'efd-v2-episode-plan-v1',
        'episodes': [asdict(p) for p in plans], 'communication': comm,
        'episode_plan_sha256': P.episode_plan_sha256(plans, comm)}))
    assert D.main(['--plan', '--episode-plan', str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['communication']['note_max_tokens'] == 256
    assert result['provider_requests'] == 0
    with pytest.raises(SystemExit):
        D.main(['--plan', '--episode-plan', str(path), '--policy', 'note_max_tokens=512'])
    assert 'recorded plan digest' in capsys.readouterr().err


def test_unbound_custom_plan_refused_before_any_output(tmp_path, monkeypatch):
    import run_efd_v2_pilot as D
    approval = tmp_path / 'approval.json'
    approval.write_text(json.dumps({'schema': 'efd-v2-pilot-approval-v1',
                                    'tasks': [1], 'max_episodes': 1,
                                    'hard_ceiling_usd': 1.0}))
    monkeypatch.setenv('MHGUARD_EFD_V2_LIVE', '1')
    out = tmp_path / 'output'
    with pytest.raises(SystemExit, match='does not bind'):
        D.main(['--live', '--confirm', '--tasks', '1', '--role-node-permutation',
                *map(str, SWAP), '--approval', str(approval), '--output-root', str(out)])
    assert not out.exists()
