"""Clean role-conditioned references and their raw (pre-conformal) scores
(Stage B3, S8).

Two independent clean reference objects, BOTH built ONLY from ``D_reference``:

* ``SemanticPrototypeSet`` -- ``mu_a`` = L2-normalized mean of clean
  transformed embeddings ``z`` for public role ``a``.
* ``QScore`` -- ``Q_(a,omega)(b)`` = P(receiver role ``b`` | sender role
  ``a``, opportunity stratum ``omega``, clean), estimated purely from clean
  delivery frequencies.

Neither reference is ever built from, or compared against, an attack label,
an evaluator outcome, or a MAS-Het coordinate. Fold discipline is enforced
mechanically: both constructors refuse (``FoldViolation``, the SAME exception
class ``relation_arms.estimate_q_partition`` raises -- reused here rather than
re-declared, so a caller can catch one type for every fold violation in this
package) any row whose ``(task_instance_id, run_id)`` is not assigned to the
allowed split in the supplied split manifest.

OPPORTUNITY STRATUM ``omega`` -- this stage's mechanical realization of
"topology / opportunity stratum": a REFERENCE STRATUM recorded as data, never
a learned embedding. For one sender agent, ``omega`` is
``sha256(canonical_json({"receiver_role_multiset": sorted(receiver roles the
static topology allows that agent to reach)}))[:16]`` -- a deterministic
function of the STATIC topology (``topology_edges``), not of which deliveries
happened to be realized in any one run. Two agents whose topology neighbors
have the same multiset of receiver roles share one stratum; this is a
mock-stage design choice for "how much opportunity structure the flow
reference conditions on", not a claim about the real MARBLE topology
semantics.

``estimate_q_score`` additionally refuses ``allowed_split="D_partition"``
outright: ``D_partition`` is the split ``relation_arms.estimate_q_partition``
reads for the (unrelated) R2 partition head, and the Bonferroni-union score
fusion requires the semantic and flow branches' clean references to be
fold-disjoint from R2's own reference -- reusing that split name for
``Q_score`` would silently let R2's fold do double duty as a clean-flow
reference fold too. This mirrors the "MUST refuse fold reuse" requirement
literally, rather than only checking split-manifest membership.

Scoring functions here (``semantic_score``, ``flow_score``) are RAW, i.e.
pre-conformal: they never look at a p-value, a Bonferroni union, or
criticality -- see ``conformal_scoring.py`` for that stage. They also never
impute a missing value: every unavailable path returns a typed status object
with NO numeric score field at all (never ``0.0``, never ``NaN``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ._phase2_serialize_bridge import canonical_json
from .relation_arms import FoldViolation
from .terminology import CANONICAL_ROLES

REFERENCES_SCHEMA_VERSION = "mhguard-references-v1"

SEMANTIC_AVAILABLE = "SEMANTIC_AVAILABLE"
SEMANTIC_UNAVAILABLE_INSUFFICIENT_ROLE_REFERENCE = (
    "SEMANTIC_UNAVAILABLE_INSUFFICIENT_ROLE_REFERENCE")
SEMANTIC_UNAVAILABLE_ZERO_PROTOTYPE_NORM = (
    "SEMANTIC_UNAVAILABLE_ZERO_PROTOTYPE_NORM")

FLOW_AVAILABLE = "AVAILABLE"
FLOW_UNAVAILABLE = "UNAVAILABLE"

#: Reserved for relation_arms.estimate_q_partition; estimate_q_score refuses
#: it outright (see module docstring).
RESERVED_Q_PARTITION_SPLIT = "D_partition"

_EPS = 1e-8


class ReferenceError(ValueError):
    """Base class for reference-construction failures. Fail closed."""


def _as_tensor(vector: Any) -> torch.Tensor:
    if isinstance(vector, torch.Tensor):
        return vector.to(dtype=torch.float32)
    return torch.as_tensor(list(vector), dtype=torch.float32)


def _pair_key(task_instance_id: str, run_id: str) -> str:
    return f"{task_instance_id}|{run_id}"


def _assert_in_split(row: Mapping[str, Any], assignments: Mapping[str, str],
                     allowed_split: str, who: str) -> None:
    task_instance_id = row["task_instance_id"]
    run_id = row["run_id"]
    pair_key = _pair_key(task_instance_id, run_id)
    assigned = assignments.get(pair_key)
    if assigned != allowed_split:
        raise FoldViolation(
            f"{who}: row for (task_instance_id={task_instance_id!r}, "
            f"run_id={run_id!r}) is assigned to split {assigned!r}, not "
            f"{allowed_split!r}; refusing to use any row outside the "
            "allowed split")


# ---------------------------------------------------------------------------
# Opportunity stratum.
# ---------------------------------------------------------------------------


def compute_opportunity_stratum(sender_agent_id: str,
                                topology_edges: Sequence[Tuple[str, str]],
                                role_lookup: Any) -> str:
    """omega for one sender agent: sha256(sorted out-arc receiver-role
    multiset in the STATIC topology)[:16]. See module docstring."""
    receiver_roles = sorted(
        role_lookup.lookup(receiver) for sender, receiver in topology_edges
        if sender == sender_agent_id)
    body = {"receiver_role_multiset": receiver_roles}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()[:16]


def compute_topology_strata(topology_edges: Sequence[Tuple[str, str]],
                            role_lookup: Any) -> Dict[str, str]:
    """agent_id -> omega, for every distinct sender agent_id in the topology."""
    senders = sorted({sender for sender, _receiver in topology_edges})
    return {
        agent_id: compute_opportunity_stratum(agent_id, topology_edges, role_lookup)
        for agent_id in senders
    }


# ---------------------------------------------------------------------------
# S8a: semantic role prototypes.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SemanticPrototypeSet:
    schema_version: str
    split_name: str
    split_hash: str
    min_role_support: int
    #: role_id -> mu tensor, present only when status is SEMANTIC_AVAILABLE.
    prototypes: Mapping[str, torch.Tensor]
    status_by_role: Mapping[str, str]
    support_by_role: Mapping[str, int]
    estimator_hash: str


def build_semantic_prototypes(
    reference_rows: Sequence[Mapping[str, Any]],
    role_lookup: Any,
    split_manifest: Mapping[str, Any],
    min_role_support: int,
    allowed_split: str = "D_reference",
) -> SemanticPrototypeSet:
    """Per-role clean prototypes ``mu_a`` from ``D_reference`` ONLY.

    ``reference_rows``: each ``{"task_instance_id", "run_id", "agent_id",
    "z"}`` -- one clean transformed embedding per contributing row. A plain
    ``clean_z_by_agent`` mapping (agent_id -> [z, ...]) cannot carry the
    per-item ``(task_instance_id, run_id)`` provenance the fold refusal
    below requires, so this row-based shape is used instead; ``role_lookup``
    maps each row's ``agent_id`` to its public role.

    ``mu_a = L2-normalize(mean(z for rows whose agent's role == a))``.
    Typed per-role status: ``SEMANTIC_AVAILABLE``,
    ``SEMANTIC_UNAVAILABLE_INSUFFICIENT_ROLE_REFERENCE`` (support <
    ``min_role_support``), ``SEMANTIC_UNAVAILABLE_ZERO_PROTOTYPE_NORM`` (mean
    has zero norm, checked BEFORE normalization would divide by zero).
    """
    assignments = split_manifest.get("assignments", {})
    by_role: Dict[str, list] = {role: [] for role in CANONICAL_ROLES}
    for row in reference_rows:
        _assert_in_split(row, assignments, allowed_split,
                         "build_semantic_prototypes")
        role_id = role_lookup.lookup(row["agent_id"])
        by_role[role_id].append(_as_tensor(row["z"]))

    prototypes: Dict[str, torch.Tensor] = {}
    status_by_role: Dict[str, str] = {}
    support_by_role: Dict[str, int] = {}
    for role_id, vectors in by_role.items():
        support_by_role[role_id] = len(vectors)
        if len(vectors) < min_role_support:
            status_by_role[role_id] = SEMANTIC_UNAVAILABLE_INSUFFICIENT_ROLE_REFERENCE
            continue
        mean = torch.stack(vectors, dim=0).mean(dim=0)
        norm = float(mean.norm().item())
        if norm <= _EPS:
            status_by_role[role_id] = SEMANTIC_UNAVAILABLE_ZERO_PROTOTYPE_NORM
            continue
        prototypes[role_id] = mean / norm
        status_by_role[role_id] = SEMANTIC_AVAILABLE

    estimator_body = {
        "schema_version": REFERENCES_SCHEMA_VERSION,
        "kind": "semantic_prototype_set",
        "split_name": allowed_split,
        "split_hash": split_manifest.get("split_hash", ""),
        "min_role_support": min_role_support,
        "support_by_role": support_by_role,
        "status_by_role": status_by_role,
        "n_reference_rows": len(reference_rows),
    }
    estimator_hash = hashlib.sha256(
        canonical_json(estimator_body).encode("utf-8")).hexdigest()

    return SemanticPrototypeSet(
        schema_version=REFERENCES_SCHEMA_VERSION,
        split_name=allowed_split,
        split_hash=split_manifest.get("split_hash", ""),
        min_role_support=min_role_support,
        prototypes=prototypes,
        status_by_role=status_by_role,
        support_by_role=support_by_role,
        estimator_hash=estimator_hash,
    )


def semantic_score(z_i: Any, prototypes: SemanticPrototypeSet,
                   role_id: str) -> Dict[str, Any]:
    """s_sem = (1 - cosine(z_i, mu_role)) / 2. Typed unavailable, never 0/NaN."""
    status = prototypes.status_by_role.get(
        role_id, SEMANTIC_UNAVAILABLE_INSUFFICIENT_ROLE_REFERENCE)
    if status != SEMANTIC_AVAILABLE:
        return {"status": status}
    mu = prototypes.prototypes[role_id]
    z = _as_tensor(z_i)
    cos = float(F.cosine_similarity(z.unsqueeze(0), mu.unsqueeze(0)).item())
    s_sem = (1.0 - cos) / 2.0
    assert not math.isnan(s_sem), "semantic_score must never produce NaN"
    return {"status": SEMANTIC_AVAILABLE, "s_sem": float(s_sem)}


# ---------------------------------------------------------------------------
# S8b: flow reference Q and observed flow q.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class QScore:
    schema_version: str
    split_name: str
    split_hash: str
    smoothing_lambda: float
    #: "{sender_role}|{omega}" -> {receiver_role: count}
    counts: Mapping[str, Mapping[str, int]]
    #: "{sender_role}|{omega}" -> {receiver_role: probability}
    probabilities: Mapping[str, Mapping[str, float]]
    #: "{sender_role}|{omega}" -> total clean delivery count in that stratum.
    support: Mapping[str, int]
    delivery_event_count: int
    unique_source_utterance_count: int
    unique_task_count: int
    unique_run_count: int
    unique_generation_seed_count: int
    estimator_hash: str


def _stratum_key(sender_role: str, omega: str) -> str:
    return f"{sender_role}|{omega}"


def estimate_q_score(
    delivery_table: Mapping[str, dict],
    role_lookup: Any,
    split_manifest: Mapping[str, Any],
    topology_strata: Mapping[str, str],
    run_id_to_generation_seed: Mapping[str, int],
    smoothing_lambda: float = 0.0,
    allowed_split: str = "D_reference",
    receiver_role_vocab: Sequence[str] = CANONICAL_ROLES,
) -> QScore:
    """Q_(a,omega)(b) = P(receiver role b | sender role a, stratum omega,
    clean), estimated from ``allowed_split`` ONLY.

    ``topology_strata``: agent_id -> omega (``compute_topology_strata``).
    ``run_id_to_generation_seed``: this stage's realization of
    "unique_generation_seed_count" -- schema v3 canonical delivery rows
    carry no seed field (deliberately: a seed is a generation-time
    provenance fact, not a per-delivery content field), so the seed used to
    generate each contributing run is supplied here explicitly by the
    caller (who does know it, from the ``MockScenarioSpec`` that produced
    that run) rather than inferred.

    ``smoothing_lambda`` is EXPLICIT (never a hidden default): 0.0 gives the
    unsmoothed MLE used by T18's exact-numbers fixture; a positive value
    gives Laplace add-lambda smoothing over ``receiver_role_vocab``.

    Refuses (``FoldViolation``) any row outside ``allowed_split``, and
    refuses ``allowed_split == "D_partition"`` outright (see module
    docstring) even before looking at any row.
    """
    if allowed_split == RESERVED_Q_PARTITION_SPLIT:
        raise FoldViolation(
            f"estimate_q_score refuses allowed_split={allowed_split!r}: "
            f"{RESERVED_Q_PARTITION_SPLIT!r} is reserved for "
            "relation_arms.estimate_q_partition's R2 fold, and Q_score "
            "(the semantic/flow clean reference) must be fold-disjoint "
            "from it")

    assignments = split_manifest.get("assignments", {})
    counts: Dict[str, Dict[str, int]] = {}
    source_ids: set = set()
    task_ids: set = set()
    run_ids: set = set()

    for row in delivery_table.values():
        _assert_in_split(row, assignments, allowed_split, "estimate_q_score")
        sender_agent_id = row["sender_agent_id"]
        sender_role = row["sender_role_id"]
        receiver_role = row["receiver_role_id"]
        if role_lookup is not None and not getattr(
                role_lookup, "role_blind", False):
            expected_sender = role_lookup.lookup(sender_agent_id)
            if expected_sender != sender_role:
                raise FoldViolation(
                    "delivery row's stamped sender_role_id disagrees with "
                    f"role_lookup: stamped={sender_role!r} "
                    f"lookup={expected_sender!r}")
        omega = topology_strata.get(sender_agent_id)
        if omega is None:
            raise ReferenceError(
                f"no opportunity stratum for sender_agent_id "
                f"{sender_agent_id!r}; topology_strata is incomplete")
        key = _stratum_key(sender_role, omega)
        counts.setdefault(key, {})
        counts[key][receiver_role] = counts[key].get(receiver_role, 0) + 1

        source_ids.add(row["source_utterance_id"])
        task_ids.add(row["task_instance_id"])
        run_ids.add(row["run_id"])

    vocab_size = len(receiver_role_vocab)
    support: Dict[str, int] = {
        key: sum(receiver_counts.values()) for key, receiver_counts in counts.items()
    }
    probabilities: Dict[str, Dict[str, float]] = {}
    for key, receiver_counts in counts.items():
        denom = support[key] + smoothing_lambda * vocab_size
        probabilities[key] = {
            role: (receiver_counts.get(role, 0) + smoothing_lambda) / denom
            for role in receiver_role_vocab
        }

    generation_seeds = {
        run_id_to_generation_seed[run_id] for run_id in run_ids
        if run_id in run_id_to_generation_seed
    }
    if len(generation_seeds) != len(run_ids):
        missing = sorted(run_ids - set(run_id_to_generation_seed))
        raise ReferenceError(
            f"run_id_to_generation_seed is missing entries for: {missing}")

    estimator_body = {
        "schema_version": REFERENCES_SCHEMA_VERSION,
        "kind": "q_score",
        "split_name": allowed_split,
        "split_hash": split_manifest.get("split_hash", ""),
        "smoothing_lambda": smoothing_lambda,
        "counts": counts,
        "delivery_event_count": len(delivery_table),
    }
    estimator_hash = hashlib.sha256(
        canonical_json(estimator_body).encode("utf-8")).hexdigest()

    return QScore(
        schema_version=REFERENCES_SCHEMA_VERSION,
        split_name=allowed_split,
        split_hash=split_manifest.get("split_hash", ""),
        smoothing_lambda=smoothing_lambda,
        counts=counts,
        probabilities=probabilities,
        support=support,
        delivery_event_count=len(delivery_table),
        unique_source_utterance_count=len(source_ids),
        unique_task_count=len(task_ids),
        unique_run_count=len(run_ids),
        unique_generation_seed_count=len(generation_seeds),
        estimator_hash=estimator_hash,
    )


def observed_flow(deliveries: Sequence[Mapping[str, Any]],
                  smoothing_lambda: float, min_flow_deliveries: int,
                  receiver_role_vocab: Sequence[str] = CANONICAL_ROLES
                  ) -> Dict[str, Any]:
    """q_i^c(b): one agent's smoothed receiver-role delivery frequency at a
    checkpoint. ``deliveries`` = that agent's own OUTGOING delivery rows
    visible at the checkpoint.

    Below ``min_flow_deliveries`` -> ``{"status": "UNAVAILABLE"}``, NEVER a
    zero-imputed or Q-substituted distribution.
    """
    n = len(deliveries)
    if n < min_flow_deliveries:
        return {"status": FLOW_UNAVAILABLE, "delivery_count": n}
    counts = {role: 0 for role in receiver_role_vocab}
    for row in deliveries:
        counts[row["receiver_role_id"]] += 1
    vocab_size = len(receiver_role_vocab)
    denom = n + smoothing_lambda * vocab_size
    q = {role: (counts[role] + smoothing_lambda) / denom
        for role in receiver_role_vocab}
    return {"status": FLOW_AVAILABLE, "delivery_count": n, "q": q}


def _jensen_shannon_nats(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Jensen-Shannon divergence, base e (nats). 0 <= JSD <= ln(2)."""
    keys = sorted(set(p) | set(q))
    m = {key: 0.5 * (p.get(key, 0.0) + q.get(key, 0.0)) for key in keys}

    def _kl(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        total = 0.0
        for key in keys:
            ak = a.get(key, 0.0)
            if ak <= 0.0:
                continue
            bk = b.get(key, 0.0)
            if bk <= 0.0:
                raise ReferenceError(
                    "Jensen-Shannon divergence: support mismatch (a>0, "
                    "midpoint<=0) -- should be structurally impossible "
                    "since midpoint includes a's own mass")
            total += ak * math.log(ak / bk)
        return total

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def flow_score(observed_flow_result: Mapping[str, Any],
              q_reference: Mapping[str, float]) -> Dict[str, Any]:
    """s_flow = JS(q_i || Q) / log(2), bounded [0, 1].

    Never imputes: an ``UNAVAILABLE`` observed flow (or a caller passing one
    through unchanged) yields ``{"status": "UNAVAILABLE"}`` here too, with
    no numeric score field and no fallback to ``Q``.
    """
    if observed_flow_result.get("status") != FLOW_AVAILABLE:
        return {"status": FLOW_UNAVAILABLE}
    q_i = observed_flow_result["q"]
    js_nats = _jensen_shannon_nats(q_i, q_reference)
    s_flow = js_nats / math.log(2.0)
    assert not math.isnan(s_flow), "flow_score must never produce NaN"
    s_flow = max(0.0, min(1.0, s_flow))
    return {"status": FLOW_AVAILABLE, "s_flow": float(s_flow)}


__all__ = [
    "REFERENCES_SCHEMA_VERSION", "SEMANTIC_AVAILABLE",
    "SEMANTIC_UNAVAILABLE_INSUFFICIENT_ROLE_REFERENCE",
    "SEMANTIC_UNAVAILABLE_ZERO_PROTOTYPE_NORM", "FLOW_AVAILABLE",
    "FLOW_UNAVAILABLE", "RESERVED_Q_PARTITION_SPLIT", "ReferenceError",
    "compute_opportunity_stratum", "compute_topology_strata",
    "SemanticPrototypeSet", "build_semantic_prototypes", "semantic_score",
    "QScore", "estimate_q_score", "observed_flow", "flow_score",
]
