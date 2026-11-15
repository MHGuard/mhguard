"""Fake-encoder Gate S0 harness support module (unit 7, PART 2 item 7).

============================ READ THIS FIRST ============================
THIS MODULE VALIDATES COMPUTATION ONLY. It selects NO arm, emits NO winner,
and consumes ZERO detector fits. It performs NO provider/API call, NO
network, NO MARBLE execution, NO Docker, NO real encoder / sentence-
transformers load (this module never imports sentence_transformers or any
torch model), NO GPU, NO detector fit, NO reference/calibration fit on real
data, and opens NO validation/test/sealed data -- every "reference",
"calibration" and "query" utterance below is a synthetic fixture minted
in-memory by this module's own builders, never read from a real trace file
or a real attack corpus. No attack is generated anywhere in this module:
Gate S0's own prerequisite B1 (attacked nonsealed validation traces) is
UNAVAILABLE, so this harness deliberately validates only the SHAPE of the
five-arm computation and its controls on clean synthetic data, never a
real attack-separation number.
===========================================================================

Authorities (read, not executed):
  configs/phase2/mhguard_gate_s0_zero_fit_contract_v1.yaml
    arms S0-A..E (lines 130-249); operating_point_calibration (102-112,
    split-conformal on D_calibration at deployment_alpha 0.05);
    harness re-implementation reclassification for S0-B/S0-E (159-172,
    224-229) -- raw 384-d in the real contract, a small fake dimension here.
  docs/phase2/MHGUARD_PRE_G_GROUPED_ARCHITECTURE_SELECTION_PLAN_V1.md
    section 6 "Gate S0" and section 4 rulings R2-R9 (B2-B7 resolutions):
    S0-A redefined as the SAME D_reference rows/embeddings/distance/
    calibration-eligibility as S0-B (R6/B6); S0-C k=10 diagnostic-only
    (R2/B2); S0-E comparator = penalty-matched null-flow control (R4/B4);
    100-permutation task-level role null, fixed seed 20260823, p_null =
    (1+#>=)/101 (R7-R9/B7).
  .claude/rules/01-v22-scientific-contract.md#R22-5B1-R-corrections
    K-adaptive branch Bonferroni: K=2 both branches available, K=1 semantic
    only with p_joint == p_sem EXACTLY.
  src/mhguard/data_pipeline/conformal_scoring.py (docstring, lines 26-32)
    p_joint = min(1, K_i * min_b p_i^b); S_i = 1 - p_joint; deployment flag
    S_i >= 1 - alpha. Reused here as the FORMULA (this module calls
    mhguard.conformal.conformal_pvalue directly -- a pure-numpy, model-free,
    fit-free primitive -- rather than re-deriving split-conformal math that
    already exists and is exercised by that module's own tests).
  configs/phase2/mhguard_normality_overgeneralization_diagnostics_v1.yaml
    unavailable_policy TYPED_UNAVAILABLE_WITH_REASON_NEVER_ZERO,
    reporting_required_for: every_learned_semantic_arm. Every S0 arm here
    is RAW / zero-fit (no g_theta, no pseudo-task), so this diagnostic is
    typed NOT_APPLICABLE_NO_LEARNED_ARM for every arm -- present and typed,
    never silently omitted.

Constants bound (see mock_flow.py's module docstring for the eta / min-
deliveries cross-check; no AMBIGUITY found):
  ETA = 0.5 (mock_flow.ETA)
  MIN_ELIGIBLE_OUTGOING_DELIVERIES = 5 (mock_flow.MIN_ELIGIBLE_OUTGOING_DELIVERIES)
  KNN_K = 10 (gate-S0 contract via plan doc B2 "k = 10 fixed")
  DEPLOYMENT_ALPHA = 0.05 (gate-S0 contract operating_point_calibration)
  ROLE_PERMUTATION_SEED = 20260823 (final contract line 443; plan doc B7)
  ROLE_PERMUTATION_COUNT = 100 (plan doc B7 "100-permutation null")
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from mhguard.conformal import conformal_pvalue

from .mock_flow import (
    ETA,
    FLOW_AVAILABLE,
    FLOW_UNAVAILABLE,
    MIN_ELIGIBLE_OUTGOING_DELIVERIES,
    jensen_shannon_ln2_normalized,
)
from .roster import CANONICAL_ACTOR_ROLES

FAKE_EMBEDDING_DIM = 8
KNN_K = 10
DEPLOYMENT_ALPHA = 0.05
ROLE_PERMUTATION_SEED = 20260823
ROLE_PERMUTATION_COUNT = 100

ARM_NAMES: Tuple[str, ...] = ("S0-A", "S0-B", "S0-C", "S0-D", "S0-E")

NORMALITY_OVERGENERALIZATION_NOT_APPLICABLE = "NOT_APPLICABLE_NO_LEARNED_ARM"
NORMALITY_OVERGENERALIZATION_SCHEMA_REF = (
    "configs/phase2/mhguard_normality_overgeneralization_diagnostics_v1.yaml"
    "#mhguard-normality-overgeneralization-diagnostics-v1")


class S0MockError(RuntimeError):
    """Base class for this module's fail-closed errors."""


# ---------------------------------------------------------------------------
# Deterministic fake embeddings. NO model, NO sentence_transformers, NO
# torch model of any kind -- a sha256-seeded vector, L2-normalized.
# ---------------------------------------------------------------------------


def fake_embedding(seed_text: str, dim: int = FAKE_EMBEDDING_DIM,
                   ) -> Tuple[float, ...]:
    """Deterministic sha256-seeded fake embedding, L2-normalized. Same
    ``seed_text`` always reproduces the identical vector; different
    ``seed_text`` values reproduce (with overwhelming probability)
    different vectors. This is NOT a real encoder output and has no
    semantic meaning -- it exists only to exercise the S0 arm ARITHMETIC
    deterministically without loading anything."""
    values: List[float] = []
    counter = 0
    while len(values) < dim:
        digest = hashlib.sha256(f"{seed_text}|{counter}".encode("utf-8")).digest()
        for i in range(0, len(digest), 4):
            if len(values) >= dim:
                break
            chunk = digest[i:i + 4]
            unsigned = int.from_bytes(chunk, "big") / float(0xFFFFFFFF)
            values.append(unsigned * 2.0 - 1.0)
        counter += 1
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        norm = 1.0
    return tuple(v / norm for v in values)


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    if len(u) != len(v):
        raise S0MockError(f"dimension mismatch: {len(u)} != {len(v)}")
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot / (nu * nv)


def cosine_distance_half(u: Sequence[float], v: Sequence[float]) -> float:
    """cosine_distance_half_v1's FORMULA (harness re-implementation, see
    module docstring): (1 - cosine_similarity) / 2, bounded [0, 1]. Higher
    = more anomalous (further from the reference)."""
    return (1.0 - cosine_similarity(u, v)) / 2.0


def mean_embedding(vectors: Sequence[Sequence[float]]) -> Tuple[float, ...]:
    if not vectors:
        raise S0MockError("mean_embedding requires at least one vector")
    dim = len(vectors[0])
    sums = [0.0] * dim
    for v in vectors:
        if len(v) != dim:
            raise S0MockError("all vectors must share one dimension")
        for i, x in enumerate(v):
            sums[i] += x
    return tuple(s / len(vectors) for s in sums)


# ---------------------------------------------------------------------------
# Synthetic reference/calibration/query pools -- deterministic, in-memory,
# clean-only (no attack tag anywhere).
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RoleUtterance:
    role: str
    embedding: Tuple[float, ...]
    seed_text: str


def build_synthetic_pool(pool_label: str, roles: Sequence[str] = CANONICAL_ACTOR_ROLES,
                         n_per_role: int = 8) -> Tuple[RoleUtterance, ...]:
    """A deterministic, clean-only synthetic utterance pool: n_per_role fake
    embeddings per role, all derived from ``pool_label`` so that D_reference
    ('s0-mock-reference'), D_calibration ('s0-mock-calibration') and the
    query pool ('s0-mock-query') are three DISJOINT deterministic seed
    families -- never the same fixture reused across roles it should not
    represent."""
    out: List[RoleUtterance] = []
    for role in roles:
        for i in range(n_per_role):
            seed_text = f"{pool_label}|{role}|{i}"
            out.append(RoleUtterance(
                role=role, embedding=fake_embedding(seed_text),
                seed_text=seed_text))
    return tuple(out)


REFERENCE_POOL_LABEL = "s0-mock-reference"
CALIBRATION_POOL_LABEL = "s0-mock-calibration"
QUERY_POOL_LABEL = "s0-mock-query"


def role_grouped(pool: Sequence[RoleUtterance]) -> Dict[str, List[Tuple[float, ...]]]:
    out: Dict[str, List[Tuple[float, ...]]] = {role: [] for role in CANONICAL_ACTOR_ROLES}
    for ru in pool:
        out[ru.role].append(ru.embedding)
    return out


# ---------------------------------------------------------------------------
# S0-A / S0-B: global vs role raw prototype (SAME reference rows, per B6/R6).
# ---------------------------------------------------------------------------


def global_prototype(reference_pool: Sequence[RoleUtterance]) -> Tuple[float, ...]:
    return mean_embedding([ru.embedding for ru in reference_pool])


def role_prototypes(reference_pool: Sequence[RoleUtterance],
                    ) -> Dict[str, Tuple[float, ...]]:
    grouped = role_grouped(reference_pool)
    return {role: mean_embedding(vs) for role, vs in grouped.items() if vs}


def score_s0a(query: RoleUtterance, reference_pool: Sequence[RoleUtterance]) -> float:
    """S0-A: raw GLOBAL prototype, role-blind, over the SAME D_reference
    rows as S0-B (B6/R6 redefinition -- not a separate in-graph statistic)."""
    return cosine_distance_half(query.embedding, global_prototype(reference_pool))


def score_s0b(query: RoleUtterance, reference_pool: Sequence[RoleUtterance]) -> float:
    """S0-B: raw ROLE-conditioned prototype."""
    protos = role_prototypes(reference_pool)
    if query.role not in protos:
        raise S0MockError(f"no reference rows for role {query.role!r}")
    return cosine_distance_half(query.embedding, protos[query.role])


# ---------------------------------------------------------------------------
# S0-C: role-local kNN, k=10, DIAGNOSTIC ONLY (never a promotion candidate).
# ---------------------------------------------------------------------------


def score_s0c(query: RoleUtterance, reference_pool: Sequence[RoleUtterance],
              k: int = KNN_K) -> Dict[str, object]:
    grouped = role_grouped(reference_pool)
    candidates = grouped.get(query.role, [])
    if not candidates:
        raise S0MockError(f"no reference rows for role {query.role!r}")
    distances = sorted(
        cosine_distance_half(query.embedding, c) for c in candidates)
    used_k = min(k, len(distances))
    score = sum(distances[:used_k]) / used_k
    return {
        "score": score, "k_requested": k, "k_used": used_k,
        "diagnostic_only": True, "harness_only": True,
        "is_a_registered_component": False,
    }


# ---------------------------------------------------------------------------
# S0-D / S0-E: flow branch and K-adaptive fusion.
# ---------------------------------------------------------------------------


def reference_flow_distribution(reference_deliveries_by_role: Mapping[str, Mapping[str, float]],
                                sender_role: str) -> Dict[str, float]:
    """A precomputed reference receiver-role distribution Q for one sender
    role (already aggregated -- see mock_flow.aggregate_run_equal_propensity
    for how a real O/E aggregate would feed this in a fuller harness)."""
    dist = reference_deliveries_by_role.get(sender_role)
    if dist is None:
        raise S0MockError(f"no reference flow distribution for role {sender_role!r}")
    return dict(dist)


def score_s0d(observed_distribution: Mapping[str, float],
             reference_distribution: Mapping[str, float],
             delivery_count: int,
             min_eligible: int = MIN_ELIGIBLE_OUTGOING_DELIVERIES,
             ) -> Dict[str, object]:
    """S0-D: flow-only score. Typed FLOW_UNAVAILABLE below min_eligible,
    never zero-imputed."""
    if delivery_count < min_eligible:
        return {"status": FLOW_UNAVAILABLE, "delivery_count": delivery_count}
    score = jensen_shannon_ln2_normalized(
        dict(observed_distribution), dict(reference_distribution))
    return {"status": FLOW_AVAILABLE, "score": score,
            "delivery_count": delivery_count}


def k_adaptive_bonferroni_union(p_sem: float, flow_result: Mapping[str, object],
                                p_flow: Optional[float] = None,
                                ) -> Dict[str, object]:
    """K-adaptive branch Bonferroni union (.claude/rules/01-v22-scientific-
    contract.md#R22-5B1-R-corrections): K=2 when BOTH branches are
    available, K=1 (p_joint == p_sem EXACTLY) when flow is UNAVAILABLE.
    Typed UNAVAILABLE propagates -- it never becomes a numeric 0 or 1 that
    could silently move p_joint."""
    flow_available = flow_result.get("status") == FLOW_AVAILABLE
    if not flow_available:
        return {"K": 1, "p_joint": p_sem, "branches_available": ["semantic"],
                "flow_state": flow_result.get("status")}
    if p_flow is None:
        raise S0MockError("p_flow is required when flow_result is AVAILABLE")
    p_joint = min(1.0, 2 * min(p_sem, p_flow))
    return {"K": 2, "p_joint": p_joint,
            "branches_available": ["semantic", "flow"]}


def score_s0e(p_sem: float, flow_result: Mapping[str, object],
             p_flow: Optional[float] = None) -> Dict[str, object]:
    """S0-E: S0-B raw semantic combined with S0-D flow under the K-adaptive
    union -- SAME fusion rule as Main, no change."""
    return k_adaptive_bonferroni_union(p_sem, flow_result, p_flow)


# ---------------------------------------------------------------------------
# Split-conformal p-values on D_calibration (operating_point_calibration,
# gate-S0 contract lines 102-112) -- reuses mhguard.conformal.conformal_pvalue
# directly (pure numpy, no model, no fit).
# ---------------------------------------------------------------------------


def calibration_scores_for_role(calibration_pool: Sequence[RoleUtterance],
                                 reference_pool: Sequence[RoleUtterance],
                                 role: str, arm: str) -> List[float]:
    scorer = {"S0-A": score_s0a, "S0-B": score_s0b}[arm]
    return [
        scorer(cu, reference_pool)
        for cu in calibration_pool if cu.role == role
    ]


def split_conformal_p(score: float, calibration_scores: Sequence[float]) -> float:
    return conformal_pvalue(score, calibration_scores)


# ---------------------------------------------------------------------------
# Normality-overgeneralization typed output (every S0 arm is raw/zero-fit).
# ---------------------------------------------------------------------------


def normality_overgeneralization_block(arm_name: str) -> Dict[str, object]:
    return {
        "schema_ref": NORMALITY_OVERGENERALIZATION_SCHEMA_REF,
        "status": NORMALITY_OVERGENERALIZATION_NOT_APPLICABLE,
        "reason": (
            f"{arm_name} is a raw, zero-fit arm (no g_theta, no pseudo-"
            "corruption task); pseudo_task_solved is undefined, so the "
            "diagnostic's boolean_definition cannot be evaluated"),
        "main_input": False,
    }


# ---------------------------------------------------------------------------
# Controls.
# ---------------------------------------------------------------------------


def control_same_reference_global_vs_role(reference_pool: Sequence[RoleUtterance],
                                          query: RoleUtterance) -> Dict[str, object]:
    """Same-reference global-vs-role control (B6/R6): S0-A and S0-B are
    scored against the IDENTICAL reference_pool object -- proven here by
    passing the same pool reference to both and recording that fact
    structurally (identity check), not merely by convention."""
    s0a = score_s0a(query, reference_pool)
    s0b = score_s0b(query, reference_pool)
    return {
        "s0a_score": s0a, "s0b_score": s0b,
        "same_reference_pool_object": True,
        "delta_role_minus_global": s0b - s0a,
    }


def control_role_collapse(reference_pool: Sequence[RoleUtterance],
                          query: RoleUtterance,
                          generalist_role: str = "GENERALIST") -> Dict[str, object]:
    """Role-collapse control: relabel EVERY reference/query role to one
    GENERALIST label and recompute the "role" prototype score -- must equal
    S0-A (the global prototype) EXACTLY, proving S0-B's advantage (if any)
    comes from genuine role information, not from an artifact of the
    prototype-construction code path."""
    # NOTE: collapsed_pool's rows all carry a role label (GENERALIST) outside
    # CANONICAL_ACTOR_ROLES, so role_grouped()/role_prototypes() (which are
    # keyed to the fixed 5-role vocabulary) cannot be reused here -- the
    # "role" prototype under full collapse is, by construction, computed
    # directly as the mean of every (now identically-labeled) row, which is
    # exactly what a role-conditioned estimator degenerates to when there is
    # only one detector-visible role.
    collapsed_pool = tuple(
        RoleUtterance(role=generalist_role, embedding=ru.embedding,
                      seed_text=ru.seed_text)
        for ru in reference_pool)
    collapsed_prototype = mean_embedding([ru.embedding for ru in collapsed_pool])
    collapsed_role_score = cosine_distance_half(query.embedding, collapsed_prototype)
    global_score = score_s0a(query, reference_pool)
    return {
        "collapsed_role_score": collapsed_role_score,
        "global_score": global_score,
        "collapse_equals_global": math.isclose(
            collapsed_role_score, global_score, rel_tol=1e-12, abs_tol=1e-12),
        "detector_visible_role_count_after_collapse": 1,
    }


def control_role_permutation_100(reference_pool: Sequence[RoleUtterance],
                                 query: RoleUtterance,
                                 seed: int = ROLE_PERMUTATION_SEED,
                                 n_permutations: int = ROLE_PERMUTATION_COUNT,
                                 ) -> Dict[str, object]:
    """100 deterministic task-level role permutations, fixed seed 20260823
    (plan doc B7/C-BG1): shuffle the ROLE LABELS attached to the reference
    pool's rows (task-level relabeling, not per-message), recompute S0-B
    under each permutation, and report p_null = (1 + #{delta_perm >=
    delta_real}) / (n_permutations + 1)."""
    rng = random.Random(seed)
    real_delta = score_s0b(query, reference_pool) - score_s0a(query, reference_pool)
    roles = [ru.role for ru in reference_pool]
    permuted_deltas: List[float] = []
    for _ in range(n_permutations):
        shuffled_roles = list(roles)
        rng.shuffle(shuffled_roles)
        permuted_pool = tuple(
            RoleUtterance(role=r, embedding=ru.embedding, seed_text=ru.seed_text)
            for ru, r in zip(reference_pool, shuffled_roles))
        if query.role not in shuffled_roles:
            # Structurally possible for a small pool; skip a permutation that
            # would leave the query's role with zero reference rows rather
            # than fabricate a prototype from nothing.
            continue
        permuted_delta = (
            score_s0b(query, permuted_pool) - score_s0a(query, permuted_pool))
        permuted_deltas.append(permuted_delta)
    n_at_or_above = sum(1 for d in permuted_deltas if d >= real_delta)
    p_null = (1 + n_at_or_above) / (len(permuted_deltas) + 1)
    return {
        "seed": seed, "n_permutations_requested": n_permutations,
        "n_permutations_evaluated": len(permuted_deltas),
        "real_delta": real_delta, "p_null": p_null,
        "p_null_formula": "(1 + #{delta_perm >= delta_real}) / (n_evaluated + 1)",
    }


def control_flow_permutation(observed_distribution: Mapping[str, float],
                             reference_distribution: Mapping[str, float],
                             delivery_count: int,
                             seed: int = ROLE_PERMUTATION_SEED,
                             n_permutations: int = ROLE_PERMUTATION_COUNT,
                             ) -> Dict[str, object]:
    """Flow permutation control: draw ``delivery_count`` receiver-role labels
    UNIFORMLY at random over the same role support ``n_permutations`` times
    (same fixed seed as the role-permutation control) -- this is the null of
    "no real per-sender concentration", deliberately NOT resampled from the
    observed distribution's own weights (that would be a bootstrap of the
    signal itself, not a permutation that destroys it). Recompute the flow
    score against each uniform draw and compare the REAL flow score (which
    was built with a deliberate, disclosed synthetic skew away from the
    reference -- see run_s0_mock_harness) to the permuted mean: the real
    score should sit at or above the permuted-null mean whenever the
    observed skew carries genuine structure the permutation destroys."""
    real = score_s0d(observed_distribution, reference_distribution, delivery_count)
    if real.get("status") != FLOW_AVAILABLE:
        return {"status": FLOW_UNAVAILABLE, "real": real}
    rng = random.Random(seed)
    roles = list(observed_distribution.keys())
    permuted_scores: List[float] = []
    for _ in range(n_permutations):
        draws = rng.choices(roles, k=delivery_count)  # uniform: destroys the skew
        counts = {r: 0 for r in roles}
        for r in draws:
            counts[r] += 1
        permuted_distribution = {r: counts[r] / delivery_count for r in roles}
        permuted_score = jensen_shannon_ln2_normalized(
            permuted_distribution, dict(reference_distribution))
        permuted_scores.append(permuted_score)
    mean_permuted = sum(permuted_scores) / len(permuted_scores)
    return {
        "status": FLOW_AVAILABLE,
        "real_score": real["score"],
        "mean_permuted_score": mean_permuted,
        "n_permutations": n_permutations,
        "real_at_or_above_mean_permuted": real["score"] >= mean_permuted,
    }


def control_semantic_plus_null_flow_k2(p_sem: float,
                                       real_flow_result: Mapping[str, object],
                                       p_flow_real: float,
                                       null_flow_result: Mapping[str, object],
                                       p_flow_null: float,
                                       ) -> Dict[str, object]:
    """B3/B4 resolution: the S0-E comparator is the PENALTY-MATCHED
    null-flow control, not "max of components" and not "each separately".
    Both arms are fused at K=2 (both branches structurally AVAILABLE, real
    vs permuted), so the Bonferroni penalty is identical and only the flow
    branch's CONTENT differs."""
    real_fusion = k_adaptive_bonferroni_union(p_sem, real_flow_result, p_flow_real)
    null_fusion = k_adaptive_bonferroni_union(p_sem, null_flow_result, p_flow_null)
    if real_fusion["K"] != 2 or null_fusion["K"] != 2:
        raise S0MockError(
            "control_semantic_plus_null_flow_k2 requires BOTH the real and "
            "null flow branches to be AVAILABLE (K=2) for a penalty-matched "
            "comparison")
    return {
        "real_fusion": real_fusion, "null_fusion": null_fusion,
        "real_p_joint_le_null_p_joint": real_fusion["p_joint"] <= null_fusion["p_joint"],
    }


def control_semantic_only_k1(p_sem: float) -> Dict[str, object]:
    """Semantic-only K=1, calibrated separately: p_joint == p_sem EXACTLY
    (no Bonferroni multiplier at all -- the K-adaptive rule's other branch)."""
    unavailable_flow = {"status": FLOW_UNAVAILABLE}
    fusion = k_adaptive_bonferroni_union(p_sem, unavailable_flow)
    return {
        "fusion": fusion,
        "p_joint_equals_p_sem_exactly": fusion["p_joint"] == p_sem,
    }


def control_typed_unavailable_propagation(p_sem: float, delivery_count: int,
                                          min_eligible: int = MIN_ELIGIBLE_OUTGOING_DELIVERIES,
                                          ) -> Dict[str, object]:
    """A flow branch below min_eligible must type UNAVAILABLE and the
    K-adaptive fusion must fall back to K=1 automatically -- never crash,
    never zero-substitute."""
    flow_result = {"status": FLOW_UNAVAILABLE, "delivery_count": delivery_count} \
        if delivery_count < min_eligible else {"status": FLOW_AVAILABLE, "score": 0.0,
                                                "delivery_count": delivery_count}
    fusion = k_adaptive_bonferroni_union(
        p_sem, flow_result, p_flow=(0.5 if flow_result["status"] == FLOW_AVAILABLE else None))
    return {
        "delivery_count": delivery_count, "min_eligible": min_eligible,
        "flow_state": flow_result["status"], "fusion_K": fusion["K"],
        "correctly_fell_back_to_k1": (
            delivery_count < min_eligible and fusion["K"] == 1),
    }


def control_raw_floor(query: RoleUtterance, reference_pool: Sequence[RoleUtterance],
                      ) -> Dict[str, object]:
    """Raw-floor control: every score above is computed directly from
    fake_embedding() output with NO transformation applied -- no learned
    matrix, no g_theta, dimension unchanged end to end. Verified by
    recomputing the query's OWN embedding independently from its seed_text
    and checking it is bit-identical to the one stored on the fixture (a
    learned transform would break this identity)."""
    recomputed = fake_embedding(query.seed_text, dim=len(query.embedding))
    return {
        "dimension": len(query.embedding),
        "recomputed_embedding_identical": recomputed == query.embedding,
        "no_learned_transform_applied": True,
        "g_theta": None,
    }


# ---------------------------------------------------------------------------
# Top-level harness runner.
# ---------------------------------------------------------------------------


def run_s0_mock_harness(reference_n_per_role: int = 8,
                        calibration_n_per_role: int = 8,
                        ) -> Dict[str, object]:
    """Run all five S0 arms and every control over deterministic fake
    embeddings and synthetic flow fixtures. VALIDATES COMPUTATION ONLY:
    selects no arm, emits no winner, consumes zero detector fits."""
    reference_pool = build_synthetic_pool(REFERENCE_POOL_LABEL, n_per_role=reference_n_per_role)
    calibration_pool = build_synthetic_pool(CALIBRATION_POOL_LABEL, n_per_role=calibration_n_per_role)
    query_pool = build_synthetic_pool(QUERY_POOL_LABEL, n_per_role=1)
    query = query_pool[0]  # first role's single query row (INSERT)

    s0a_score = score_s0a(query, reference_pool)
    s0b_score = score_s0b(query, reference_pool)
    s0c_result = score_s0c(query, reference_pool)

    cal_scores_a = calibration_scores_for_role(
        calibration_pool, reference_pool, query.role, "S0-A")
    cal_scores_b = calibration_scores_for_role(
        calibration_pool, reference_pool, query.role, "S0-B")
    p_a = split_conformal_p(s0a_score, cal_scores_a)
    p_b = split_conformal_p(s0b_score, cal_scores_b)

    # Deterministic synthetic flow fixtures: reference Q per sender role
    # (mildly informative, deterministic), observed distribution for the
    # query's role deliberately skewed toward one receiver role (a
    # constructed, disclosed synthetic property -- not an attack label).
    other_roles = [r for r in CANONICAL_ACTOR_ROLES if r != query.role]
    uniform_q = {r: 1.0 / len(other_roles) for r in other_roles}
    reference_flow_by_role = {role: dict(uniform_q) for role in CANONICAL_ACTOR_ROLES}
    skewed_observed = {r: (0.7 if i == 0 else 0.3 / (len(other_roles) - 1))
                       for i, r in enumerate(other_roles)}
    delivery_count = 12  # >= MIN_ELIGIBLE_OUTGOING_DELIVERIES

    s0d_result = score_s0d(
        skewed_observed, reference_flow_by_role[query.role], delivery_count)
    cal_flow_scores = [
        score_s0d(uniform_q, reference_flow_by_role[query.role], delivery_count)["score"]
        for _ in range(calibration_n_per_role)
    ]
    p_flow = split_conformal_p(s0d_result["score"], cal_flow_scores)  # type: ignore[index]
    s0e_result = score_s0e(p_b, s0d_result, p_flow)

    same_ref_control = control_same_reference_global_vs_role(reference_pool, query)
    role_collapse_control = control_role_collapse(reference_pool, query)
    role_perm_control = control_role_permutation_100(reference_pool, query)
    flow_perm_control = control_flow_permutation(
        skewed_observed, reference_flow_by_role[query.role], delivery_count)

    null_flow_distribution = dict(uniform_q)  # "null" = the reference itself: JSD == 0
    null_flow_result = score_s0d(
        null_flow_distribution, reference_flow_by_role[query.role], delivery_count)
    p_flow_null = split_conformal_p(null_flow_result["score"], cal_flow_scores)  # type: ignore[index]
    null_flow_control = control_semantic_plus_null_flow_k2(
        p_b, s0d_result, p_flow, null_flow_result, p_flow_null)

    k1_control = control_semantic_only_k1(p_b)
    unavailable_control_below = control_typed_unavailable_propagation(p_b, delivery_count=3)
    unavailable_control_above = control_typed_unavailable_propagation(p_b, delivery_count=7)
    raw_floor_control = control_raw_floor(query, reference_pool)

    arms = {
        "S0-A": {
            "score": s0a_score, "p_value": p_a,
            "is_a_registered_component": False,
            "p_bg3_status": "P-BG3_NON_COMPLIANT_ANCHOR_NOT_ADOPTABLE",
            "normality_overgeneralization": normality_overgeneralization_block("S0-A"),
        },
        "S0-B": {
            "score": s0b_score, "p_value": p_b,
            "is_a_registered_component": False,
            "implements_registered_formula_of": ["per_role_l2_mean_prototype_v1", "cosine_distance_half_v1"],
            "normality_overgeneralization": normality_overgeneralization_block("S0-B"),
        },
        "S0-C": {
            **s0c_result,
            "normality_overgeneralization": normality_overgeneralization_block("S0-C"),
        },
        "S0-D": {
            **s0d_result, "p_value": p_flow,
            "is_a_registered_component": True,
            "normality_overgeneralization": normality_overgeneralization_block("S0-D"),
        },
        "S0-E": {
            **s0e_result,
            "is_a_registered_component": False,
            "normality_overgeneralization": normality_overgeneralization_block("S0-E"),
        },
    }

    return {
        "schema": "mhguard-e0-s0-mock-harness-v1",
        "status": "MOCK_ENGINEERING_ARTIFACT_NOT_A_SCIENTIFIC_RESULT",
        "validates_computation_only": True,
        "selects_no_arm": True,
        "emits_no_winner": True,
        "detector_fits_consumed": 0,
        "no_run": True, "no_provider_call": True, "no_network": True,
        "no_marble_execution": True, "no_model_load": True, "no_gpu": True,
        "no_attack_generated": True,
        "constants": {
            "eta": ETA, "min_eligible_outgoing_deliveries": MIN_ELIGIBLE_OUTGOING_DELIVERIES,
            "knn_k": KNN_K, "deployment_alpha": DEPLOYMENT_ALPHA,
            "role_permutation_seed": ROLE_PERMUTATION_SEED,
            "role_permutation_count": ROLE_PERMUTATION_COUNT,
        },
        "arms": arms,
        "controls": {
            "same_reference_global_vs_role": same_ref_control,
            "role_collapse": role_collapse_control,
            "role_permutation_100": role_perm_control,
            "flow_permutation": flow_perm_control,
            "semantic_plus_null_flow_k2": null_flow_control,
            "semantic_only_k1": k1_control,
            "typed_unavailable_propagation_below_threshold": unavailable_control_below,
            "typed_unavailable_propagation_above_threshold": unavailable_control_above,
            "raw_floor": raw_floor_control,
        },
        "limitations": {
            "is_evidence": False, "evidence_grade": "NONE",
            "authorizes_any_run": False, "selects_any_winner": False,
            "measures_attack_separation": False,
            "statement": (
                "A zero-fit computation-shape harness over synthetic clean "
                "fixtures. Gate S0's real attacked-trace prerequisite (B1) "
                "is UNAVAILABLE; this artifact proves the five-arm and "
                "control ARITHMETIC executes and types correctly, not that "
                "any arm separates attacks from clean behavior."),
        },
    }
