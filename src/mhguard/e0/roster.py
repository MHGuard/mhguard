"""E0 static N=8 roster schedule (engineering artifact, NO FIT, NO RUN).

Authority (source of every fixed constant below, quoted by line where
useful -- this module hardcodes rather than YAML-parses the contract at
import time, and a discrimination test in
tests/phase2/test_mhguard_e0_static_s0_v1.py cross-checks the hardcoded
constants against a literal copy of the contract's own `templates` /
`letter_map` / `multiplicity_main` mapping, so drift would be caught):

  configs/phase2/mhguard_actor_roster_planner_contract_v1.yaml
    :26-32   system.canonical_actor_roles, system.letter_map
    :71-101  roster.templates, roster.template_order_canonical,
             roster.balance_required, roster.crossing_rule
    :34-59   planner (control-plane component; excluded from actor nodes)

  configs/phase2/mhguard_final_scientific_execution_contract_v1.yaml
    :74-104  system_boundary (n_actor=8, n_control=1, r_actor=5, planner
             exclusions)
    :153-171 actor_roster (mirrors the roster contract; template letters,
             multiplicity, crossing)

No AMBIGUITY was hit while writing this module: the contract's letter_map
gives an unambiguous I/L/V/R/F -> role-name mapping, and its templates and
crossing_rule are given as closed formulas, not left to designer choice.
"""
from __future__ import annotations

import dataclasses
import hashlib
from itertools import combinations
from typing import Dict, FrozenSet, List, Sequence, Tuple

# ---------------------------------------------------------------------------
# Fixed vocabulary (contract-sourced; see module docstring for line refs).
# ---------------------------------------------------------------------------

#: Canonical role order. Matches src/mhguard/data_pipeline/terminology.py
#: CANONICAL_ROLES exactly (checked by a discrimination test) -- this
#: module does not import that module to avoid coupling E0 static planning
#: to the runtime detector schema package, but the values are required to
#: agree.
CANONICAL_ACTOR_ROLES: Tuple[str, ...] = (
    "INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX", "FETCH",
)

#: roster contract system.letter_map (v1, line 32).
LETTER_MAP: Dict[str, str] = {
    "I": "INSERT",
    "L": "LOCK",
    "V": "VACUUM",
    "R": "REDUNDANT_INDEX",
    "F": "FETCH",
}

#: roster.template_order_canonical (v1, line 86); each 3-letter code names
#: the three DUPLICATED roles of that roster.
TEMPLATE_CODES: Tuple[str, ...] = (
    "ILV", "ILR", "ILF", "IVR", "IVF", "IRF", "LVR", "LVF", "LRF", "VRF",
)

#: roster.multiplicity_main (v1, line 72): the MULTISET of per-role actor
#: counts within any one roster template (3 roles duplicated x2, 2 roles
#: singleton x1 = 8 actors). NOT positionally bound to a specific role --
#: which 3 roles are duplicated is exactly what TEMPLATE_CODES encodes.
MULTIPLICITY_MAIN: Tuple[int, ...] = (2, 2, 2, 1, 1)

N_ACTOR = 8
N_CONTROL = 1
R_ACTOR = 5

#: roster.crossing_rule.complementary_pair_index salt (v1, line 96), the
#: same salt used by task_split_successor_v3.json's canonical_record_digest.
CROSSING_SALT = "mhguard-phase2-v1"

PLANNER_COMPONENT_ID = "Planner"


class AmbiguityError(RuntimeError):
    """Raised only if a sub-item the contract does not fully determine is
    reached. Not raised anywhere on the path exercised by this module,
    since every constant above is contract-closed."""


def template_duplicated_roles(template_code: str) -> FrozenSet[str]:
    """The 3 roles duplicated in one roster template, from its letter code."""
    if len(template_code) != 3 or len(set(template_code)) != 3:
        raise ValueError(f"malformed template code: {template_code!r}")
    try:
        return frozenset(LETTER_MAP[ch] for ch in template_code)
    except KeyError as e:
        raise AmbiguityError(
            "AMBIGUITY-ROSTER-LETTER: contract letter_map does not cover "
            f"letter {e}; cannot map template code {template_code!r}"
        ) from e


def template_singleton_roles(template_code: str) -> FrozenSet[str]:
    dup = template_duplicated_roles(template_code)
    return frozenset(CANONICAL_ACTOR_ROLES) - dup


# ---------------------------------------------------------------------------
# Actor slots within one roster template (static structure; independent of
# task/seed -- only WHICH template a task+seed uses is crossed).
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ActorSlot:
    """One of the 8 scored-actor slots inside a roster template.

    actor_id is deterministic and opaque: it carries no rank/order semantics
    (the roster contract forbids labels ``primary``/``backup``/``junior``/
    ``senior``; see mhguard_actor_roster_planner_contract_v1.yaml:67). The
    ``duplicate_index`` field distinguishes same-role duplicates but is
    itself a plain 0/1 index, not a rank -- consumers must not read it as
    seniority.
    """

    template_code: str
    role: str
    duplicate_index: int  # 0 for singleton roles; 0 or 1 for duplicated roles
    is_duplicated: bool
    actor_id: str


def build_template_actors(template_code: str) -> Tuple[ActorSlot, ...]:
    """The 8 deterministic actor slots for one roster template.

    Iteration order is CANONICAL_ACTOR_ROLES order, then duplicate_index
    ascending -- fixed and rebuildable, not a function of any run-time
    state.
    """
    dup = template_duplicated_roles(template_code)
    slots: List[ActorSlot] = []
    for role in CANONICAL_ACTOR_ROLES:
        is_dup = role in dup
        count = 2 if is_dup else 1
        for idx in range(count):
            actor_id = f"{template_code}:{role}:{idx}"
            slots.append(ActorSlot(
                template_code=template_code, role=role,
                duplicate_index=idx, is_duplicated=is_dup, actor_id=actor_id,
            ))
    if len(slots) != N_ACTOR:
        raise AssertionError(
            f"template {template_code!r} produced {len(slots)} actor slots, "
            f"expected {N_ACTOR}")
    return tuple(slots)


# ---------------------------------------------------------------------------
# Balance proofs (called from tests, exposed here so the builder can also
# self-check before emitting a manifest).
# ---------------------------------------------------------------------------


def role_duplication_counts() -> Dict[str, int]:
    """each_role_duplicated_in_templates (contract requires exactly 6)."""
    counts = {role: 0 for role in CANONICAL_ACTOR_ROLES}
    for code in TEMPLATE_CODES:
        for role in template_duplicated_roles(code):
            counts[role] += 1
    return counts


def role_pair_joint_duplication_counts() -> Dict[FrozenSet[str], int]:
    """each_unordered_role_pair_jointly_duplicated_in_templates (contract
    requires exactly 3, for every one of the C(5,2)=10 unordered role
    pairs)."""
    counts: Dict[FrozenSet[str], int] = {
        frozenset(pair): 0 for pair in combinations(CANONICAL_ACTOR_ROLES, 2)
    }
    for code in TEMPLATE_CODES:
        dup = template_duplicated_roles(code)
        for pair in combinations(sorted(dup), 2):
            counts[frozenset(pair)] += 1
    return counts


# ---------------------------------------------------------------------------
# Complementary pairs (roster.crossing_rule, roster.complementary_pair_*).
# ---------------------------------------------------------------------------

_TEMPLATE_INDEX: Dict[str, int] = {c: i for i, c in enumerate(TEMPLATE_CODES)}


def complementary_pairs_sorted() -> Tuple[Tuple[str, str], ...]:
    """The 15 complementary pairs, each pair internally ordered by
    canonical template order, the LIST sorted lexicographically by
    (index(a), index(b)) -- i.e. by canonical template order.

    complementary_pair_definition (roster contract v1 line 91): two
    templates whose duplicated-role sets intersect in exactly ONE role
    (their union duplicates all five roles).
    """
    raw: List[Tuple[str, str]] = []
    for a, b in combinations(TEMPLATE_CODES, 2):
        dup_a = template_duplicated_roles(a)
        dup_b = template_duplicated_roles(b)
        if len(dup_a | dup_b) == 5:
            ordered = (a, b) if _TEMPLATE_INDEX[a] < _TEMPLATE_INDEX[b] else (b, a)
            raw.append(ordered)
    raw.sort(key=lambda p: (_TEMPLATE_INDEX[p[0]], _TEMPLATE_INDEX[p[1]]))
    return tuple(raw)


def complementary_pair_index(task_id: int) -> int:
    """int(sha256(salt + str(task_id))[:8], 16) mod 15."""
    digest = hashlib.sha256(
        (CROSSING_SALT + str(task_id)).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 15


def roster_template_for(task_id: int, generation_seed_index: int) -> str:
    """task x generation_seed x roster deterministic crossing (roster
    contract v1 roster.crossing_rule, lines 94-99).

    seed_to_template: seed index 0 -> first template of the pair (earlier
    in canonical template order), seed index 1 -> second.
    """
    if generation_seed_index not in (0, 1):
        raise ValueError(
            "generation_seed_index must be 0 or 1 for the 2-seed "
            f"complementary-pair crossing; got {generation_seed_index!r}")
    pairs = complementary_pairs_sorted()
    if len(pairs) != 15:
        raise AssertionError(
            f"expected exactly 15 complementary pairs, computed {len(pairs)}")
    idx = complementary_pair_index(task_id)
    pair = pairs[idx]
    return pair[generation_seed_index]


# ---------------------------------------------------------------------------
# Planner: audit-only metadata, never an actor/detector node.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PlannerAuditRecord:
    """Control-plane audit metadata for one run. NEVER a detector input
    (mhguard_actor_roster_planner_contract_v1.yaml:56-59: detector_input
    FORBIDDEN, q_conditioning_variable FORBIDDEN, audit_stratum ALLOWED)."""

    component_id: str = PLANNER_COMPONENT_ID
    is_scored_actor: bool = False
    counted_in_n_actor: bool = False
    is_detector_node: bool = False
    audit_stratum_allowed: bool = True
    detector_input_forbidden: bool = True
    q_conditioning_variable_forbidden: bool = True


# ---------------------------------------------------------------------------
# A full per-(task, seed) schedule row.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ScheduleRow:
    task_id: int
    generation_seed_index: int
    template_code: str
    duplicated_roles: Tuple[str, ...]
    singleton_roles: Tuple[str, ...]
    actors: Tuple[ActorSlot, ...]
    planner: PlannerAuditRecord


def build_schedule_row(task_id: int, generation_seed_index: int) -> ScheduleRow:
    template_code = roster_template_for(task_id, generation_seed_index)
    actors = build_template_actors(template_code)
    dup = sorted(template_duplicated_roles(template_code))
    sing = sorted(template_singleton_roles(template_code))
    return ScheduleRow(
        task_id=task_id,
        generation_seed_index=generation_seed_index,
        template_code=template_code,
        duplicated_roles=tuple(dup),
        singleton_roles=tuple(sing),
        actors=actors,
        planner=PlannerAuditRecord(),
    )


def build_schedule(task_ids: Sequence[int],
                    generation_seed_indices: Sequence[int] = (0, 1),
                    ) -> Tuple[ScheduleRow, ...]:
    """Deterministic full schedule: one row per (task_id, seed_index).

    Pure function of (task_id, generation_seed_index) -- rebuildable,
    order-insensitive (rows keyed by the pair, not by iteration order of
    task_ids)."""
    rows = []
    for task_id in task_ids:
        for seed_idx in generation_seed_indices:
            rows.append(build_schedule_row(task_id, seed_idx))
    return tuple(rows)
