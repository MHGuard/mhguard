"""E0 static coverage ledger (engineering artifact, NO FIT, NO RUN, NO
model output inspected anywhere in this module).

Combines a roster schedule (src/mhguard/e0/roster.py) with one or more
candidate meshes (src/mhguard/e0/mesh.py) into support counts used to
decide (later, at unit 8, with real pilot data) whether a topology gives
adequate role and ordered-role-pair coverage. This module computes NOTHING
from anomaly scores, detector performance, or any model output -- it is a
pure function of (schedule structure, mesh structure).

Actor-slot <-> mesh-node correspondence: a roster template's 8 ActorSlot
values are produced in a fixed canonical order (roster.build_template_actors:
CANONICAL_ACTOR_ROLES order, then duplicate_index ascending). A mesh's 8
nodes are the opaque integers 0..7. This module maps actor slot at position
i (0-indexed, in that fixed order) to mesh node i -- a deterministic,
static correspondence, not learned or fit from data.

Authority for the two required checks:
  configs/phase2/mhguard_final_scientific_execution_contract_v1.yaml
    :184-193 e0_selection_allowed_signals (role/pair opportunity coverage,
             same-role support, etc. -- all computable without scores)
    :194     e0_selection_forbidden_signals (anomaly_scores, auprc,
             attack_labels, ... -- NONE of these are read here)
  configs/phase2/mhguard_data_collection_precision_contract_v1.yaml
    :36      e0_clean_support_pilot.inspected (opportunity_coverage,
             delivery_support, ordered_role_pair_support, same_role_support,
             ... anomaly_score_inspected: false)
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Sequence, Tuple

from .mesh import Mesh
from .roster import CANONICAL_ACTOR_ROLES, ScheduleRow

#: The 20 ordered cross-role pairs (5 roles, excluding self-pairs), per
#: final_scientific_execution_contract_v1.yaml:187
#: "all_20_ordered_cross_role_pair_support".
ORDERED_CROSS_ROLE_PAIRS: Tuple[Tuple[str, str], ...] = tuple(
    (a, b) for a in CANONICAL_ACTOR_ROLES for b in CANONICAL_ACTOR_ROLES
    if a != b
)
assert len(ORDERED_CROSS_ROLE_PAIRS) == 20


class ConfoundError(RuntimeError):
    """Raised by assert_not_confounded: the schedule confounds every task
    with a single roster template or a single topology and must not be
    treated as an adequately covering static schedule."""


def assert_not_confounded(schedule: Sequence[ScheduleRow],
                           topology_names: Sequence[str]) -> None:
    """Reject a schedule that confounds every task with a single roster OR
    a single topology (final contract e0_selection_allowed_signals /
    data-collection precision contract's coverage-inspection design
    presuppose both vary)."""
    templates_used = {row.template_code for row in schedule}
    if len(templates_used) <= 1:
        raise ConfoundError(
            "schedule confounds every task with a single roster template: "
            f"{sorted(templates_used)!r}; the E0 crossing rule requires "
            "task x seed x roster variation")
    if len(set(topology_names)) <= 1:
        raise ConfoundError(
            "coverage ledger requested for a single topology "
            f"{list(topology_names)!r}; the E0 pilot design pairs "
            "MESH-24 and MESH-40 and a single-topology ledger would "
            "confound topology with every other factor")


@dataclasses.dataclass(frozen=True)
class RoleSupport:
    role: str
    task_count: int
    run_count: int
    seed_count: int
    duplicate_role_run_count: int


@dataclasses.dataclass(frozen=True)
class OrderedPairSupport:
    sender_role: str
    receiver_role: str
    opportunity_count: int
    unique_task_count: int
    unique_run_count: int
    seed_count: int


@dataclasses.dataclass(frozen=True)
class SameRoleSupport:
    role: str
    duplicated_run_count: int
    connected_run_count: int  # rows where the 2 same-role actors have a
                               # mesh arc between them (either direction)


def _row_actor_node(row: ScheduleRow) -> Dict[str, int]:
    """actor_id -> mesh node index (position in the row's fixed canonical
    actor order)."""
    return {slot.actor_id: i for i, slot in enumerate(row.actors)}


def role_support_for_schedule(schedule: Sequence[ScheduleRow],
                               ) -> Dict[str, RoleSupport]:
    out: Dict[str, RoleSupport] = {}
    for role in CANONICAL_ACTOR_ROLES:
        tasks = set()
        runs = 0
        seeds = set()
        dup_runs = 0
        for row in schedule:
            present = any(a.role == role for a in row.actors)
            if not present:
                continue
            tasks.add(row.task_id)
            runs += 1
            seeds.add(row.generation_seed_index)
            if role in row.duplicated_roles:
                dup_runs += 1
        out[role] = RoleSupport(
            role=role, task_count=len(tasks), run_count=runs,
            seed_count=len(seeds), duplicate_role_run_count=dup_runs,
        )
    return out


def ordered_pair_support_for_mesh(schedule: Sequence[ScheduleRow],
                                   mesh: Mesh,
                                   ) -> Dict[Tuple[str, str], OrderedPairSupport]:
    out: Dict[Tuple[str, str], OrderedPairSupport] = {}
    for pair in ORDERED_CROSS_ROLE_PAIRS:
        sender_role, receiver_role = pair
        opp_count = 0
        tasks = set()
        run_count = 0
        seeds = set()
        for row in schedule:
            node_of = _row_actor_node(row)
            role_of_node = {node_of[a.actor_id]: a.role for a in row.actors}
            row_opp = 0
            for s, t in mesh.opportunity_arcs:
                if role_of_node[s] == sender_role and role_of_node[t] == receiver_role:
                    row_opp += 1
            if row_opp > 0:
                opp_count += row_opp
                tasks.add(row.task_id)
                run_count += 1
                seeds.add(row.generation_seed_index)
        out[pair] = OrderedPairSupport(
            sender_role=sender_role, receiver_role=receiver_role,
            opportunity_count=opp_count, unique_task_count=len(tasks),
            unique_run_count=run_count, seed_count=len(seeds),
        )
    return out


def same_role_support_for_mesh(schedule: Sequence[ScheduleRow], mesh: Mesh,
                                ) -> Dict[str, SameRoleSupport]:
    out: Dict[str, SameRoleSupport] = {}
    for role in CANONICAL_ACTOR_ROLES:
        dup_runs = 0
        connected_runs = 0
        for row in schedule:
            if role not in row.duplicated_roles:
                continue
            dup_runs += 1
            same_role_actors = [a for a in row.actors if a.role == role]
            assert len(same_role_actors) == 2, (
                f"role {role!r} marked duplicated in row for task "
                f"{row.task_id} but has {len(same_role_actors)} actors")
            node_of = _row_actor_node(row)
            u = node_of[same_role_actors[0].actor_id]
            v = node_of[same_role_actors[1].actor_id]
            arcs = set(mesh.opportunity_arcs)
            if (u, v) in arcs or (v, u) in arcs:
                connected_runs += 1
        out[role] = SameRoleSupport(
            role=role, duplicated_run_count=dup_runs,
            connected_run_count=connected_runs,
        )
    return out


def zero_opportunity_cells(pair_support: Dict[Tuple[str, str], OrderedPairSupport],
                            ) -> Tuple[Tuple[str, str], ...]:
    return tuple(sorted(
        pair for pair, s in pair_support.items() if s.opportunity_count == 0
    ))


@dataclasses.dataclass(frozen=True)
class CoverageLedger:
    topology_name: str
    role_support: Dict[str, RoleSupport]
    ordered_pair_support: Dict[Tuple[str, str], OrderedPairSupport]
    same_role_support: Dict[str, SameRoleSupport]
    zero_opportunity_pairs: Tuple[Tuple[str, str], ...]


def build_coverage_ledger(schedule: Sequence[ScheduleRow], mesh: Mesh,
                           ) -> CoverageLedger:
    """Coverage ledger for ONE mesh over the given schedule. Callers building
    the E0 static manifest should call this once per candidate mesh and
    call assert_not_confounded(schedule, [mesh1.name, mesh2.name, ...])
    across the whole set before treating the manifest as adequate."""
    role_supp = role_support_for_schedule(schedule)
    pair_supp = ordered_pair_support_for_mesh(schedule, mesh)
    same_role_supp = same_role_support_for_mesh(schedule, mesh)
    zero_cells = zero_opportunity_cells(pair_supp)
    return CoverageLedger(
        topology_name=mesh.name,
        role_support=role_supp,
        ordered_pair_support=pair_supp,
        same_role_support=same_role_supp,
        zero_opportunity_pairs=zero_cells,
    )


def build_coverage_ledgers(schedule: Sequence[ScheduleRow],
                            meshes: Sequence[Mesh],
                            ) -> Dict[str, CoverageLedger]:
    """Coverage ledgers for every mesh in ``meshes``, after asserting the
    joint (schedule, topology-set) is not confounded."""
    assert_not_confounded(schedule, [m.name for m in meshes])
    return {mesh.name: build_coverage_ledger(schedule, mesh) for mesh in meshes}


# ---------------------------------------------------------------------------
# JSON-serializable projection (for the builder script's manifest).
# ---------------------------------------------------------------------------


def ledger_to_jsonable(ledger: CoverageLedger) -> Dict[str, object]:
    return {
        "topology_name": ledger.topology_name,
        "role_support": {
            role: dataclasses.asdict(rs)
            for role, rs in sorted(ledger.role_support.items())
        },
        "ordered_pair_support": [
            dataclasses.asdict(s)
            for pair, s in sorted(ledger.ordered_pair_support.items())
        ],
        "same_role_support": {
            role: dataclasses.asdict(sr)
            for role, sr in sorted(ledger.same_role_support.items())
        },
        "zero_opportunity_pairs": [list(p) for p in ledger.zero_opportunity_pairs],
    }
