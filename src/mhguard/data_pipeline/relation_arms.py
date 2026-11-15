"""Relation arms R0 / R1 / R2, conditioned ONLY on c_(j->i) = (sender_role_id,
receiver_role_id) (Stage B2, S6).

Three separate arms, NEVER stacked: a caller passes exactly one explicit arm
id (``"R0"``, ``"R1"`` or ``"R2"``) -- there is no default arm and no code
path here that combines two arms' outputs.

* ``R0SharedLinear`` -- role-blind shared linear transform. Forbids a role
  argument outright (fails closed rather than silently ignoring it).
* ``R1RolePairFiLM`` -- role-pair FiLM with FACTORIZED shared embeddings:
  a SEPARATE ``nn.Embedding(n_roles, d_r)`` for sender roles and another
  SEPARATE ``nn.Embedding(n_roles, d_r)`` for receiver roles, concatenated
  and passed through a small shared MLP to produce ``(gamma, beta))``. No
  independent parameter matrix per ordered role pair.

  STRUCTURAL NOTE, so this is not read as duplicating
  ``mhguard.encoder.RolePairFiLM`` (read for reference ONLY; not imported or
  edited here): that class holds ONE JOINT embedding table of size
  ``n_roles * n_roles`` (one learned row per ordered role pair), looked up
  directly. A joint table can represent any function of the ordered pair;
  it has one free parameter vector per pair. ``R1RolePairFiLM`` below is a
  DIFFERENT, lower-capacity construction that can only represent functions
  expressible as ``mlp(concat(sender_emb, receiver_emb))`` -- a strictly
  smaller function class whose parameter count grows with ``n_roles``
  rather than ``n_roles**2``. This factorized shape is the ordered R22-3
  spec, not an accidental re-implementation of the joint-table module.
* ``R2PartitionHead`` -- classifies each ordered role pair into exactly one
  of ``same_role`` / ``expected_cross_role`` / ``low_support_or_unexpected``
  using a clean ``QPartition`` estimate (built ONLY from ``D_partition``,
  never from any other split -- ``estimate_q_partition`` refuses
  (``FoldViolation``) any row outside the allowed split), then conditions a
  shared transform on the (discrete) category via a small embedding + MLP,
  analogous in shape to R1's FiLM but discrete rather than continuous.

With the fixed 5-role vocabulary (``terminology.CANONICAL_ROLES``) the
maximum ordered role-pair context count is ``5 * 5 == 25``; both R1 and R2
expose ``n_max_contexts`` and it is asserted at construction time.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .terminology import CANONICAL_ROLES

ARM_R0 = "R0"
ARM_R1 = "R1"
ARM_R2 = "R2"
ARM_IDS: Tuple[str, ...] = (ARM_R0, ARM_R1, ARM_R2)

PARTITION_SAME_ROLE = "same_role"
PARTITION_EXPECTED_CROSS_ROLE = "expected_cross_role"
PARTITION_LOW_SUPPORT_OR_UNEXPECTED = "low_support_or_unexpected"
PARTITION_CATEGORIES: Tuple[str, ...] = (
    PARTITION_SAME_ROLE, PARTITION_EXPECTED_CROSS_ROLE,
    PARTITION_LOW_SUPPORT_OR_UNEXPECTED,
)

QPARTITION_SCHEMA_VERSION = "mhguard-q-partition-v1"


class RelationArmError(ValueError):
    """A relation arm received a role argument it forbids, or was missing
    one it requires. Fail closed -- never silently default."""


class FoldViolation(ValueError):
    """``estimate_q_partition`` was fed a (task_instance_id, run_id) pair
    outside the allowed split. Fail closed -- never silently drop or
    reassign an out-of-fold row."""


def build_role_index(canonical_roles: Sequence[str] = CANONICAL_ROLES) -> Dict[str, int]:
    """Deterministic role_id -> integer index map over the fixed vocabulary."""
    return {role: i for i, role in enumerate(canonical_roles)}


def n_max_contexts(n_roles: int) -> int:
    """Max ordered role-pair context count = n_roles**2 (25 for 5 roles)."""
    return n_roles * n_roles


# ---------------------------------------------------------------------------
# R0: role-blind shared linear transform.
# ---------------------------------------------------------------------------


class R0SharedLinear(nn.Module):
    """R0: role-blind shared linear transform -> L2-normalized z.

    ``transform`` raises ``RelationArmError`` if given anything other than
    ``None`` for ``roles_or_none`` -- R0 must never receive or read a role.
    """

    def __init__(self, in_dim: int, z_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.z_dim = z_dim
        self.linear = nn.Linear(in_dim, z_dim)

    def transform(
        self, views: torch.Tensor, roles_or_none: Optional[Any] = None
    ) -> torch.Tensor:
        if roles_or_none is not None:
            raise RelationArmError(
                "R0 is role-blind by construction and must never receive a "
                "role argument")
        z = self.linear(views)
        return F.normalize(z, dim=-1)


# ---------------------------------------------------------------------------
# R1: role-pair FiLM, factorized sender/receiver embeddings.
# ---------------------------------------------------------------------------


class R1RolePairFiLM(nn.Module):
    """R1: role-pair FiLM with FACTORIZED sender/receiver role embeddings.

    See module docstring for the structural contrast with
    ``mhguard.encoder.RolePairFiLM``'s joint R*R table.

    IDENTITY-INITIALIZED (gamma == 1, beta == 0 at construction), per the
    user-ratified D4 decision (R22-5R, 2026-08-19) and the approved
    ``configs/phase2/relation_3arm.yaml`` v1.1 (``initialization: identity``):
    the final layer of ``film_mlp`` starts with zero weights and a bias of
    ``[1 ... 1, 0 ... 0]``, so at init the FiLM modulation is exactly the
    identity map (``h = 1*h + 0``) for EVERY ordered role pair, a stable
    starting point for training. This SUPERSEDES the earlier R22-3 choice of
    ordinary (non-identity) initialization, which existed only to satisfy an
    incorrectly phrased T12 initial-output test. The corrected T12 contract
    (see ``tests/mhguard_pipeline/test_t12_r1_directionality.py``) requires
    REPRESENTATIONAL CAPACITY, not initial-output asymmetry: at identity
    initialization R1 legitimately equals the shared base transform, and
    with deterministic non-zero FiLM parameters (or after a controlled
    optimizer step) VACUUM->LOCK and LOCK->VACUUM must be distinguishable.
    Identity initialization does NOT mean the trained R1 arm is role-blind.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        z_dim: int,
        n_roles: int,
        role_emb_dim: int = 8,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.n_roles = n_roles
        self.n_max_contexts = n_max_contexts(n_roles)
        assert self.n_max_contexts == n_roles * n_roles

        self.shared_in = nn.Linear(in_dim, hidden_dim)
        self.sender_role_emb = nn.Embedding(n_roles, role_emb_dim)
        self.receiver_role_emb = nn.Embedding(n_roles, role_emb_dim)
        self.film_mlp = nn.Sequential(
            nn.Linear(2 * role_emb_dim, role_emb_dim),
            nn.ReLU(),
            nn.Linear(role_emb_dim, 2 * hidden_dim),
        )
        # D4 (R22-5R): identity initialization -- gamma == 1, beta == 0 at
        # construction for every ordered role pair. The parameters remain
        # fully trainable; this fixes only the STARTING POINT.
        final = self.film_mlp[-1]
        with torch.no_grad():
            final.weight.zero_()
            final.bias[:hidden_dim].fill_(1.0)
            final.bias[hidden_dim:].fill_(0.0)
        self.out = nn.Linear(hidden_dim, z_dim)

    def gamma_beta(
        self, sender_roles: torch.Tensor, receiver_roles: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_emb = self.sender_role_emb(sender_roles)
        r_emb = self.receiver_role_emb(receiver_roles)
        gamma_beta = self.film_mlp(torch.cat([s_emb, r_emb], dim=-1))
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return gamma, beta

    def transform(
        self,
        views: torch.Tensor,
        roles_or_none: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        if roles_or_none is None:
            raise RelationArmError(
                "R1 requires a (sender_roles, receiver_roles) role context; "
                "fail closed on a missing role rather than defaulting")
        sender_roles, receiver_roles = roles_or_none
        h = self.shared_in(views)
        gamma, beta = self.gamma_beta(sender_roles, receiver_roles)
        h = gamma * h + beta
        z = self.out(h)
        return F.normalize(z, dim=-1)


# ---------------------------------------------------------------------------
# R2: partition head.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class QPartition:
    """Clean, D_partition-only estimate of Q(receiver_role | sender_role)."""

    schema_version: str
    split_name: str
    split_hash: str
    min_support_used_for_estimation: int
    receiver_role_counts: Mapping[str, Mapping[str, int]]
    receiver_role_probabilities: Mapping[str, Mapping[str, float]]
    sender_role_support: Mapping[str, int]


def _pair_key(task_instance_id: str, run_id: str) -> str:
    """Same ``"{task}|{run}"`` shape as ``splits._pair_key`` (private there,
    reproduced here since it is not exported)."""
    return f"{task_instance_id}|{run_id}"


def estimate_q_partition(
    delivery_table: Mapping[str, dict],
    role_lookup_or_none: Any,
    split_manifest: Mapping[str, Any],
    allowed_split: str = "D_partition",
    min_support: int = 0,
) -> QPartition:
    """Estimate Q(receiver_role | sender_role) from ``allowed_split`` ONLY.

    Refuses (``FoldViolation``) any delivery row whose
    ``(task_instance_id, run_id)`` is not assigned to ``allowed_split`` in
    ``split_manifest`` -- never silently drops or reassigns an out-of-fold
    row. ``min_support`` is recorded on the returned ``QPartition`` as
    provenance only; it does not filter which rows are counted (the counts
    are objective) -- classification thresholds are applied later, and
    explicitly, by ``classify_role_pair`` / ``R2PartitionHead``.
    """
    assignments = split_manifest.get("assignments", {})
    counts: Dict[str, Dict[str, int]] = {}
    for row in delivery_table.values():
        task_instance_id = row["task_instance_id"]
        run_id = row["run_id"]
        pair_key = _pair_key(task_instance_id, run_id)
        assigned = assignments.get(pair_key)
        if assigned != allowed_split:
            raise FoldViolation(
                f"delivery row for (task_instance_id={task_instance_id!r}, "
                f"run_id={run_id!r}) is assigned to split {assigned!r}, not "
                f"{allowed_split!r}; estimate_q_partition refuses to use "
                "any row outside the allowed split")

        sender_role = row["sender_role_id"]
        receiver_role = row["receiver_role_id"]
        if role_lookup_or_none is not None and not getattr(
                role_lookup_or_none, "role_blind", False):
            expected_sender = role_lookup_or_none.lookup(row["sender_agent_id"])
            expected_receiver = role_lookup_or_none.lookup(row["receiver_agent_id"])
            if expected_sender != sender_role or expected_receiver != receiver_role:
                raise FoldViolation(
                    "delivery row's stamped role(s) disagree with "
                    "role_lookup: stamped="
                    f"({sender_role!r}, {receiver_role!r}) lookup="
                    f"({expected_sender!r}, {expected_receiver!r})")

        counts.setdefault(sender_role, {})
        counts[sender_role][receiver_role] = counts[sender_role].get(receiver_role, 0) + 1

    sender_role_support = {
        sender_role: sum(receiver_counts.values())
        for sender_role, receiver_counts in counts.items()
    }
    probabilities = {
        sender_role: {
            receiver_role: count / sender_role_support[sender_role]
            for receiver_role, count in receiver_counts.items()
        }
        for sender_role, receiver_counts in counts.items()
    }

    return QPartition(
        schema_version=QPARTITION_SCHEMA_VERSION,
        split_name=allowed_split,
        split_hash=split_manifest.get("split_hash", ""),
        min_support_used_for_estimation=min_support,
        receiver_role_counts=counts,
        receiver_role_probabilities=probabilities,
        sender_role_support=sender_role_support,
    )


def classify_role_pair(
    q_partition: QPartition,
    sender_role: str,
    receiver_role: str,
    min_support: int,
    probability_threshold: float,
) -> str:
    """Classify one ordered role pair.

    ``min_support`` / ``probability_threshold`` are explicit parameters,
    never hidden defaults presented as scientific choices.
    """
    if sender_role == receiver_role:
        return PARTITION_SAME_ROLE
    support = q_partition.sender_role_support.get(sender_role, 0)
    probability = q_partition.receiver_role_probabilities.get(
        sender_role, {}).get(receiver_role, 0.0)
    if support >= min_support and probability >= probability_threshold:
        return PARTITION_EXPECTED_CROSS_ROLE
    return PARTITION_LOW_SUPPORT_OR_UNEXPECTED


class R2PartitionHead(nn.Module):
    """R2: partition head. Classifies c_(j->i) into one of the three
    ``PARTITION_CATEGORIES`` and conditions a shared transform on that
    discrete category (analogous in shape to R1's FiLM, but discrete).
    """

    def __init__(
        self,
        q_partition: QPartition,
        min_support: int,
        probability_threshold: float,
        in_dim: int,
        hidden_dim: int,
        z_dim: int,
        n_roles: int,
        category_emb_dim: int = 8,
        role_index: Optional[Mapping[str, int]] = None,
    ) -> None:
        super().__init__()
        self.q_partition = q_partition
        self.min_support = min_support
        self.probability_threshold = probability_threshold
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.n_roles = n_roles
        self.n_max_contexts = n_max_contexts(n_roles)
        assert self.n_max_contexts == n_roles * n_roles

        self.role_index: Dict[str, int] = dict(role_index or build_role_index())
        self.index_role: Dict[int, str] = {i: r for r, i in self.role_index.items()}

        self.shared_in = nn.Linear(in_dim, hidden_dim)
        self.category_emb = nn.Embedding(len(PARTITION_CATEGORIES), category_emb_dim)
        self.film_mlp = nn.Sequential(
            nn.Linear(category_emb_dim, category_emb_dim),
            nn.ReLU(),
            nn.Linear(category_emb_dim, 2 * hidden_dim),
        )
        self.out = nn.Linear(hidden_dim, z_dim)

    def classify(self, sender_role: str, receiver_role: str) -> str:
        return classify_role_pair(
            self.q_partition, sender_role, receiver_role,
            self.min_support, self.probability_threshold)

    def _category_ids(
        self, sender_roles: torch.Tensor, receiver_roles: torch.Tensor
    ) -> torch.Tensor:
        category_to_id = {c: i for i, c in enumerate(PARTITION_CATEGORIES)}
        ids = []
        for sender_idx, receiver_idx in zip(
                sender_roles.tolist(), receiver_roles.tolist()):
            sender_role = self.index_role[sender_idx]
            receiver_role = self.index_role[receiver_idx]
            category = self.classify(sender_role, receiver_role)
            ids.append(category_to_id[category])
        return torch.tensor(ids, dtype=torch.long)

    def transform(
        self,
        views: torch.Tensor,
        roles_or_none: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        if roles_or_none is None:
            raise RelationArmError(
                "R2 requires a (sender_roles, receiver_roles) role context; "
                "fail closed on a missing role rather than defaulting")
        sender_roles, receiver_roles = roles_or_none
        category_ids = self._category_ids(sender_roles, receiver_roles)
        h = self.shared_in(views)
        cat_emb = self.category_emb(category_ids)
        gamma_beta = self.film_mlp(cat_emb)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        h = gamma * h + beta
        z = self.out(h)
        return F.normalize(z, dim=-1)


__all__ = [
    "ARM_R0", "ARM_R1", "ARM_R2", "ARM_IDS",
    "PARTITION_SAME_ROLE", "PARTITION_EXPECTED_CROSS_ROLE",
    "PARTITION_LOW_SUPPORT_OR_UNEXPECTED", "PARTITION_CATEGORIES",
    "QPARTITION_SCHEMA_VERSION", "RelationArmError", "FoldViolation",
    "build_role_index", "n_max_contexts", "R0SharedLinear",
    "R1RolePairFiLM", "QPartition", "estimate_q_partition",
    "classify_role_pair", "R2PartitionHead",
]
