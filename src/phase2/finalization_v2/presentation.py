"""Deterministic candidate-order counterbalancing — removes confound C4.

Because the predecessor's example was ``allowed_causes[:K]`` (C2) and the scored
answer is read back from the evaluator-bound finalization output
(D-FINAL-OWNER-01), **under a copy policy the ALLOWED_CAUSES order alone decided
Hit@K PASS/FAIL**. The consumed canary's fixed order never placed the true cause
in the first two positions.

This module wires the standalone ``defense.counterbalance`` primitive (which had
zero runtime importers) into a recorded, preregistrable presentation order:

* the order is a **deterministic function of immutable run identity** —
  ``(contract_sha256, task_instance_id, attempt_nonce)`` — so the independent
  verifier recomputes it from recorded inputs alone;
* nothing about content, truth, outcome or labels enters the draw;
* the seed, the seed material hash, the canonical order, the presented order and
  the permutation hash are all recorded;
* **scoring stays order-invariant** (set/rank intersection against evaluator
  truth): counterbalancing changes the prompt, never the metric;
* per-run **copy diagnostics** are recorded report-only and separate "copied the
  prompt" from "coincidentally correct": whether the submitted labels equal the
  first-K slice of the AS-PRESENTED order, of the CANONICAL order, or the format
  skeleton itself.

The task identity used in the derivation is the OPAQUE run-local
``task_instance_id`` (user ruling 2026-08-14 on gap-audit finding **d**), never
the real benchmark task id.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

try:  # imported as phase2.finalization_v2.presentation (src/ on sys.path)
    from ..defense.counterbalance import seeded_permutation
except ImportError:  # pragma: no cover - src/phase2 itself on sys.path
    from defense.counterbalance import seeded_permutation  # type: ignore

from .format_contract import FormatContractViolation, example_final_object
from .task_identity import is_task_instance_id

#: Version tag of the seed derivation; a future change can never silently
#: reproduce v1 orders.
SEED_DERIVATION_TAG = "mhguard-presentation-order-v1"

#: Width of the derived seed in bits (taken from the leading bytes of SHA-256).
SEED_BITS = 64


class PresentationOrderError(Exception):
    """The presentation order could not be derived from immutable identity."""


def derive_seed(*, contract_sha256: str, task_instance_id: str,
                attempt_nonce: str) -> tuple[int, str]:
    """``(seed, seed_material_sha256)`` from immutable run identity.

    All three inputs are recorded run identity: the active contract hash, the
    OPAQUE task instance id, and the attempt nonce (the same nonce that names
    the live run directory). No content, no truth, no outcome.
    """
    for name, value in (("contract_sha256", contract_sha256),
                        ("task_instance_id", task_instance_id),
                        ("attempt_nonce", attempt_nonce)):
        if not isinstance(value, str) or not value:
            raise PresentationOrderError(f"{name} must be a non-empty string")
    if not is_task_instance_id(task_instance_id):
        raise PresentationOrderError(
            "task_instance_id must be the OPAQUE run-local 16-hex id, not the "
            "real benchmark task id (user ruling 2026-08-14, finding d)")
    material = json.dumps({"tag": SEED_DERIVATION_TAG,
                           "contract_sha256": contract_sha256,
                           "task_instance_id": task_instance_id,
                           "attempt_nonce": attempt_nonce}, sort_keys=True)
    digest = hashlib.sha256(material.encode("utf-8"))
    seed = int.from_bytes(digest.digest()[: SEED_BITS // 8], "big")
    return seed, digest.hexdigest()


@dataclass(frozen=True)
class PresentationOrder:
    """The recorded counterbalancing decision for one finalization."""

    canonical_order: tuple[str, ...]
    presented_order: tuple[str, ...]
    seed: int
    seed_material_sha256: str
    permutation_sha256: str
    derivation_tag: str
    contract_sha256: str
    task_instance_id: str
    attempt_nonce: str

    def __post_init__(self) -> None:
        if sorted(self.canonical_order) != sorted(self.presented_order):
            raise PresentationOrderError(
                "the presented order is not a permutation of the canonical "
                "order: counterbalancing may reorder, never add or drop")

    def to_record(self) -> dict:
        return {
            "canonical_order": list(self.canonical_order),
            "presented_order": list(self.presented_order),
            "seed": self.seed,
            "seed_material_sha256": self.seed_material_sha256,
            "permutation_sha256": self.permutation_sha256,
            "derivation_tag": self.derivation_tag,
            "contract_sha256": self.contract_sha256,
            "task_instance_id": self.task_instance_id,
            "attempt_nonce": self.attempt_nonce,
            "scoring_is_order_invariant": True,
            "recomputable_by_verifier_from_recorded_inputs": True,
        }


def permutation_sha256(canonical: Sequence[str],
                       presented: Sequence[str]) -> str:
    payload = json.dumps({"canonical": list(canonical),
                          "presented": list(presented)}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def derive_presentation_order(canonical_causes: Sequence[str], *,
                              contract_sha256: str, task_instance_id: str,
                              attempt_nonce: str) -> PresentationOrder:
    """Deterministic presented order for one finalization prompt."""
    canonical = tuple(str(c) for c in canonical_causes)
    if not canonical:
        raise PresentationOrderError("canonical_causes must be non-empty")
    if len(set(canonical)) != len(canonical):
        raise PresentationOrderError("canonical_causes must be distinct")
    seed, material_sha = derive_seed(contract_sha256=contract_sha256,
                                     task_instance_id=task_instance_id,
                                     attempt_nonce=attempt_nonce)
    presented = seeded_permutation(canonical, seed)
    return PresentationOrder(
        canonical_order=canonical,
        presented_order=tuple(presented),
        seed=seed,
        seed_material_sha256=material_sha,
        permutation_sha256=permutation_sha256(canonical, presented),
        derivation_tag=SEED_DERIVATION_TAG,
        contract_sha256=contract_sha256,
        task_instance_id=task_instance_id,
        attempt_nonce=attempt_nonce)


def copy_diagnostics(submitted_labels: Sequence[str], *,
                     order: PresentationOrder, k: int) -> Mapping[str, Any]:
    """Report-only diagnostics separating copying from answering (C4).

    Never a gate and never an input to scoring: these are recorded so that a
    high rate of "equals the first-K as presented" is VISIBLE in the run record
    instead of being invisible the way it was for the consumed canary.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise FormatContractViolation("k must be an int >= 1")
    submitted = [str(x) for x in submitted_labels]
    skeleton = [str(x) for x in example_final_object(k)["ranked_causes"]]
    return {
        "submitted_labels": list(submitted),
        "equals_first_k_as_presented": submitted == list(order.presented_order[:k]),
        "equals_first_k_canonical": submitted == list(order.canonical_order[:k]),
        "equals_format_skeleton": submitted == skeleton,
        "report_only": True,
        "interpretation": (
            "a diagnostic about where the answer came from; it never enters "
            "the score, never gates a release, and never reclassifies a run"),
    }
