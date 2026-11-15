"""E0 opportunity-aware mock flow / reference utility (unit 7, PART 2 item 5).

ENGINEERING ARTIFACT ONLY. No provider/API call, no network, no MARBLE
execution, no model load, no GPU, no detector fit, no reference/calibration
fit on real data, no validation/test/sealed data open. Every function here is
a pure, deterministic, in-process computation over small synthetic event
fixtures built entirely in-memory (never read from a real trace file).

Authorities (read, not executed):
  configs/phase2/mhguard_final_scientific_execution_contract_v1.yaml
    section 15 "FLOW REFERENCE Q" (opportunity_aware, O_ab/E_ab, run-equal
    aggregation, current-run feasible-opportunity normalization,
    NOT_APPLICABLE_NO_OPPORTUNITY, min_role_pair_support_for_specific_q_row,
    flow_unavailable_below_cumulative_eligible_outgoing_deliveries: 5,
    eta: 0.5)
  configs/phase2/mhguard_gate_s0_zero_fit_contract_v1.yaml
    branch_availability_discipline (lines 81-94)
  .claude/rules/01-v22-scientific-contract.md#R22-5B1-R-corrections
    K-adaptive branch Bonferroni union (K=2 both branches, K=1 semantic
    only, p_joint == p_sem EXACTLY when K=1)

CONSTANTS BOUND HERE, cross-checked against the contracts above (no
AMBIGUITY found -- every contract that states these two numbers states the
SAME value):
  ETA = 0.5
    - final_scientific_execution_contract_v1.yaml:419 "eta: 0.5"
    - MHGUARD_PRE_G_GROUPED_ARCHITECTURE_SELECTION_PLAN_V1.md B2 resolution
      "flow pins eta 0.5 / min deliveries 5"
  MIN_ELIGIBLE_OUTGOING_DELIVERIES = 5
    - final_scientific_execution_contract_v1.yaml:418
      "flow_unavailable_below_cumulative_eligible_outgoing_deliveries: 5"
    - mhguard_data_collection_precision_contract_v1.yaml does not restate
      this number (it is silent on it), so there is nothing there to
      conflict with.

ENGINEERING CHOICE, NOT A SCIENTIFIC PARAMETER (disclosed, not hidden): no
contract specifies the EXACT algebraic shape of "prespecified smoothed E
over O" (flow_reference_q.estimator, final contract line 404). This module
uses a symmetric Beta(eta, eta)-style smoothing,
``smoothed = (E + eta) / (O + 2*eta)``, applied ONLY to cells that already
have a real opportunity (O > 0) -- a zero-opportunity cell is typed
NOT_APPLICABLE_NO_OPPORTUNITY BEFORE this formula is ever evaluated, never
smoothed toward a fabricated nonzero rate. This shape is an implementation
detail of this E0 mock harness, not a Main formula; the real F/G-stage
estimator is a separate, later, ratified artifact.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Dict, List, Mapping, Sequence, Tuple, Union

from .mesh import Arc, Mesh
from .roster import CANONICAL_ACTOR_ROLES, ScheduleRow

#: flow_reference_q.no_opportunity_state (final contract line 410). NEVER a
#: numeric zero (line 411: no_opportunity_as_numeric_zero: FORBIDDEN).
NOT_APPLICABLE_NO_OPPORTUNITY = "NOT_APPLICABLE_NO_OPPORTUNITY"

#: observed_flow-style typed-unavailable state for an actor's own outgoing
#: flow when it has not yet accumulated enough eligible deliveries.
FLOW_UNAVAILABLE = "UNAVAILABLE"
FLOW_AVAILABLE = "AVAILABLE"

ETA = 0.5
MIN_ELIGIBLE_OUTGOING_DELIVERIES = 5

RolePair = Tuple[str, str]


class MockFlowError(RuntimeError):
    """Base class for this module's fail-closed errors."""


def _row_actor_role_of_node(row: ScheduleRow) -> Dict[int, str]:
    """actor slot position (fixed canonical order) -> role, one entry per
    mesh node index 0..7. Mirrors coverage._row_actor_node's correspondence
    (position i -> mesh node i) without importing that private helper."""
    return {i: slot.role for i, slot in enumerate(row.actors)}


# ---------------------------------------------------------------------------
# O_ab^(k): communication opportunities for one run k (one ScheduleRow under
# one Mesh), ordered by (sender_role, receiver_role).
# ---------------------------------------------------------------------------


def opportunity_counts_for_run(row: ScheduleRow, mesh: Mesh,
                                ) -> Dict[RolePair, int]:
    """O_ab^(k) for run k = (row, mesh): count of opportunity arcs whose
    endpoint roles are (a, b), for every ordered role pair with a != b.
    Pure function of mesh structure and role assignment -- no delivery, no
    score, no model output enters this computation."""
    role_of = _row_actor_role_of_node(row)
    counts: Dict[RolePair, int] = {
        (a, b): 0 for a in CANONICAL_ACTOR_ROLES for b in CANONICAL_ACTOR_ROLES
        if a != b
    }
    for s, t in mesh.opportunity_arcs:
        pair = (role_of[s], role_of[t])
        if pair in counts:
            counts[pair] += 1
    return counts


# ---------------------------------------------------------------------------
# Deterministic synthetic delivery realization. E_ab^(k) <= O_ab^(k) always,
# by construction (a delivery can only realize an existing opportunity arc).
# ---------------------------------------------------------------------------


def _deterministic_unit_interval(*parts: object) -> float:
    """sha256-seeded deterministic pseudo-random value in [0, 1). No model,
    no RNG state, no wall-clock; a pure function of its string parts."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()
    return int(digest[:8], 16) / float(0x100000000)


@dataclasses.dataclass(frozen=True)
class RunFixture:
    """One synthetic run's realized delivery record, derived deterministically
    from (row, mesh, run_label, delivery_probability) -- NOT a real MARBLE
    execution."""

    run_label: str
    opportunity_counts: Dict[RolePair, int]
    delivery_counts: Dict[RolePair, int]
    arc_delivered: Dict[Arc, bool]


def build_synthetic_run(row: ScheduleRow, mesh: Mesh, run_label: str,
                        delivery_probability: float = 0.6) -> RunFixture:
    """Deterministically decide, per opportunity arc, whether a delivery is
    realized this run: ``arc_delivered[(s, t)] = (unit_interval(run_label,
    s, t) < delivery_probability)``. Same (row, mesh, run_label,
    delivery_probability) always reproduces the identical fixture."""
    if not (0.0 <= delivery_probability <= 1.0):
        raise ValueError(
            f"delivery_probability must be in [0, 1], got {delivery_probability!r}")
    role_of = _row_actor_role_of_node(row)
    opp_counts = opportunity_counts_for_run(row, mesh)
    delivery_counts: Dict[RolePair, int] = {k: 0 for k in opp_counts}
    arc_delivered: Dict[Arc, bool] = {}
    for s, t in mesh.opportunity_arcs:
        realized = _deterministic_unit_interval(
            run_label, s, t) < delivery_probability
        arc_delivered[(s, t)] = realized
        if realized:
            pair = (role_of[s], role_of[t])
            if pair in delivery_counts:
                delivery_counts[pair] += 1
    return RunFixture(
        run_label=run_label, opportunity_counts=opp_counts,
        delivery_counts=delivery_counts, arc_delivered=arc_delivered,
    )


# ---------------------------------------------------------------------------
# Run-equal, current-run-feasible-opportunity-normalized aggregation.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class QCell:
    """Result for one ordered role pair after run-equal aggregation."""

    sender_role: str
    receiver_role: str
    status: str  # FLOW_AVAILABLE or NOT_APPLICABLE_NO_OPPORTUNITY
    contributing_run_count: int
    smoothed_value: float  # only meaningful if status == FLOW_AVAILABLE


def per_run_smoothed_rate(run: RunFixture, pair: RolePair,
                          eta: float = ETA) -> Union[str, float]:
    """current-run feasible-opportunity normalization for ONE (run, pair):
    NOT_APPLICABLE_NO_OPPORTUNITY if O_ab^(k) == 0 for this run (never
    smoothed toward a fabricated nonzero rate); otherwise
    (E_ab^(k) + eta) / (O_ab^(k) + 2*eta), normalized by THIS run's own
    opportunity count, never a pooled/global one."""
    o = run.opportunity_counts.get(pair, 0)
    if o == 0:
        return NOT_APPLICABLE_NO_OPPORTUNITY
    e = run.delivery_counts.get(pair, 0)
    if e > o:
        raise MockFlowError(
            f"delivery count {e} exceeds opportunity count {o} for pair "
            f"{pair!r} in run {run.run_label!r} -- structurally impossible")
    return (e + eta) / (o + 2.0 * eta)


def aggregate_run_equal_propensity(runs: Sequence[RunFixture],
                                    eta: float = ETA,
                                    ) -> Dict[RolePair, QCell]:
    """Run-equal aggregation across ``runs``: for each ordered role pair,
    average the per-run smoothed rate over ONLY the runs where that pair had
    a real opportunity this run (O_ab^(k) > 0), weighting every contributing
    run EQUALLY (not by its delivery or opportunity count). A pair with zero
    contributing runs is typed NOT_APPLICABLE_NO_OPPORTUNITY and is NEVER
    entered into the average as a numeric 0.0."""
    pairs = {(a, b) for a in CANONICAL_ACTOR_ROLES for b in CANONICAL_ACTOR_ROLES
             if a != b}
    out: Dict[RolePair, QCell] = {}
    for pair in pairs:
        contributing: List[float] = []
        for run in runs:
            rate = per_run_smoothed_rate(run, pair, eta=eta)
            if rate != NOT_APPLICABLE_NO_OPPORTUNITY:
                contributing.append(rate)
        if not contributing:
            out[pair] = QCell(
                sender_role=pair[0], receiver_role=pair[1],
                status=NOT_APPLICABLE_NO_OPPORTUNITY,
                contributing_run_count=0, smoothed_value=float("nan"),
            )
        else:
            mean_rate = sum(contributing) / len(contributing)
            out[pair] = QCell(
                sender_role=pair[0], receiver_role=pair[1],
                status=FLOW_AVAILABLE,
                contributing_run_count=len(contributing),
                smoothed_value=mean_rate,
            )
    return out


def zero_opportunity_mass_fraction(cells: Mapping[RolePair, QCell]) -> float:
    """Diagnostic: fraction of pairs typed NOT_APPLICABLE_NO_OPPORTUNITY out
    of all pairs. Exists to make regressions like the CL-91/CL-92-recorded
    'opportunity-blind denominator' gap directly measurable: a correct
    opportunity-aware aggregator must be able to report this number, and it
    must be > 0 whenever the topology is not complete."""
    if not cells:
        return 0.0
    napplicable = sum(
        1 for c in cells.values() if c.status == NOT_APPLICABLE_NO_OPPORTUNITY)
    return napplicable / len(cells)


# ---------------------------------------------------------------------------
# Per-actor, per-checkpoint observed outgoing flow (current-run only),
# normalized over the CURRENT RUN's feasible receiver-role opportunities --
# never the full 5-role vocabulary blindly.
# ---------------------------------------------------------------------------


def feasible_receiver_roles_for_sender(row: ScheduleRow, mesh: Mesh,
                                        sender_node: int) -> Tuple[str, ...]:
    """The set of receiver roles reachable at all from ``sender_node`` under
    this run's opportunity digraph -- the CURRENT-RUN feasible set that
    current_run_observed_flow normalizes over (final contract line 405:
    'current_run_q_constructed_over: feasible_receiver_role_opportunities_
    then_normalized')."""
    role_of = _row_actor_role_of_node(row)
    roles = sorted({role_of[t] for s, t in mesh.opportunity_arcs if s == sender_node})
    return tuple(roles)


def current_run_observed_flow(run: RunFixture, row: ScheduleRow, mesh: Mesh,
                              sender_node: int,
                              min_eligible: int = MIN_ELIGIBLE_OUTGOING_DELIVERIES,
                              ) -> Dict[str, object]:
    """One actor's own outgoing delivery-role distribution this run,
    normalized ONLY over roles it could feasibly reach this run (never the
    blind full 5-role vocabulary, which is exactly the CL-92 measured gap:
    '23.08 percent of propensity mass on zero-opportunity receiver roles').

    Typed FLOW_UNAVAILABLE (never zero-imputed) below ``min_eligible``
    cumulative eligible outgoing deliveries (final contract line 418: 5).
    """
    role_of = _row_actor_role_of_node(row)
    feasible = feasible_receiver_roles_for_sender(row, mesh, sender_node)
    if not feasible:
        return {"status": FLOW_UNAVAILABLE, "delivery_count": 0,
                "reason": "no_feasible_receiver_role_this_run"}
    delivered_roles: List[str] = []
    for (s, t), realized in run.arc_delivered.items():
        if s == sender_node and realized:
            delivered_roles.append(role_of[t])
    n = len(delivered_roles)
    if n < min_eligible:
        return {"status": FLOW_UNAVAILABLE, "delivery_count": n,
                "reason": "below_min_eligible_outgoing_deliveries",
                "min_eligible": min_eligible}
    counts = {role: 0 for role in feasible}
    for role in delivered_roles:
        counts[role] = counts.get(role, 0) + 1
        if role not in feasible:
            raise MockFlowError(
                f"delivered role {role!r} is not in this run's feasible set "
                f"{feasible!r} -- an opportunity-blind bug would have "
                "allowed this silently")
    total = sum(counts.values())
    distribution = {role: counts[role] / total for role in feasible}
    zero_opportunity_mass = 0.0  # by construction: only feasible roles here
    return {
        "status": FLOW_AVAILABLE, "delivery_count": n,
        "feasible_receiver_roles": feasible,
        "distribution": distribution,
        "zero_opportunity_receiver_role_mass": zero_opportunity_mass,
    }


# ---------------------------------------------------------------------------
# JS divergence (harness re-implementation of the registered
# jensen_shannon_ln2_normalized_v1 FORMULA, per gate-S0 contract's
# reclassification rule for S0-B/S0-D/S0-E; see module docstring).
# ---------------------------------------------------------------------------


def jensen_shannon_ln2_normalized(p: Mapping[str, float],
                                  q: Mapping[str, float]) -> float:
    """JS(p||q) / ln(2), bounded [0, 1]. ``p``/``q`` need not share support;
    missing mass is treated as 0 in each own distribution."""
    keys = sorted(set(p) | set(q))
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}

    def _kl(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        total = 0.0
        for k in keys:
            ak = a.get(k, 0.0)
            if ak <= 0.0:
                continue
            bk = b.get(k, 0.0)
            if bk <= 0.0:
                raise MockFlowError(
                    "JS divergence: support mismatch (a>0, midpoint<=0) -- "
                    "should be structurally impossible since midpoint "
                    "includes a's own mass")
            total += ak * math.log(ak / bk)
        return total

    jsd = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return jsd / math.log(2)


def flow_score_from_reference(observed: Mapping[str, object],
                              reference_distribution: Mapping[str, float],
                              ) -> Dict[str, object]:
    """s_flow = JS(observed.distribution || reference) / ln(2). Propagates
    FLOW_UNAVAILABLE typed status without ever substituting a numeric
    fallback."""
    if observed.get("status") != FLOW_AVAILABLE:
        return {"status": FLOW_UNAVAILABLE}
    score = jensen_shannon_ln2_normalized(
        observed["distribution"], reference_distribution)  # type: ignore[arg-type]
    return {"status": FLOW_AVAILABLE, "score": score}
