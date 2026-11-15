"""Deterministic candidate-order counterbalancing + label-free schematic example.

NEW standalone scaffold module (Section L of the G1 external-defense rebase).
It addresses the two finalization-instrument confounds the source audit recorded
(docs/phase2/G1_EXTERNAL_DEFENSE_REBASE_SOURCE_AUDIT.md Section 2 rows 11-12 and
CP3; docs/phase2/MEASUREMENT_INSTRUMENT_REPAIR.md Section 2.1;
docs/phase2/NEXT_CANARY_SUCCESSOR_PLAN.md W4):

* the OLD finalization rendering (src/phase2/native_finalization.py:39 and :52 —
  retained unedited as history) embeds a fully valid, submittable worked example
  whose labels are the first K entries of the candidate list in list order, so
  under a copy policy the candidate ORDER alone could decide Hit@K PASS/FAIL;
* no deterministic, preregistrable way to counterbalance candidate order across
  runs existed anywhere in the repository (verified by repository grep before
  this module was written).

This module is wired into NOTHING: no prompt path imports it, no runtime-TCB
program references it, no active contract names it. Consuming it inside a real
prompt contract is a separate user-approved micro-decision that moves
``prompt_contract_sha256`` and therefore the release chain — never a silent
code default.

Both primitives are label-free: nothing here receives truth, attack labels,
evaluator state, or task outcomes.

Determinism basis: SHA-256-keyed Fisher-Yates over positions. Reproducible
across processes, platforms and ``PYTHONHASHSEED`` values; independent of the
``random`` module's internals.
"""
from __future__ import annotations

import hashlib
import re
from typing import Sequence, Tuple

# Version tag baked into every draw so a future algorithm change can never
# silently reproduce (or silently fail to reproduce) v1 orders.
_DERIVATION_TAG = "mhguard-counterbalance-v1"

#: Shape of a schematic placeholder label. Angle brackets are outside any real
#: candidate-label alphabet used by the benchmark, so a placeholder is
#: submission-invalid by construction: the report-only finalization validation
#: would flag it as outside the candidate set, and it can never equal a real
#: allowed label.
SCHEMATIC_LABEL_PATTERN = re.compile(r"^<label_[1-9][0-9]*>$")


def seeded_permutation(candidates: Sequence[str], seed: int) -> Tuple[str, ...]:
    """Deterministically permute ``candidates`` under an integer ``seed``.

    * Pure function of ``(tuple(candidates), seed)`` — byte-reproducible.
    * A bijection: the result is a reordering of the exact input items.
    * Position-keyed: the draw depends on the seed and position only, so a
      preregistered seed schedule fixes the counterbalancing before any
      content is seen (no outcome, truth, or content enters the draw).
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int (bool is not accepted)")
    items = [str(c) for c in candidates]
    if not items:
        raise ValueError("candidates must be non-empty")
    if len(items) != len(set(items)):
        raise ValueError("candidates must be distinct")
    # Keyed Fisher-Yates: draw index j for each position i from SHA-256.
    for i in range(len(items) - 1, 0, -1):
        digest = hashlib.sha256(
            f"{_DERIVATION_TAG}:{seed}:{i}".encode("utf-8")).digest()
        j = int.from_bytes(digest[:8], "big") % (i + 1)
        items[i], items[j] = items[j], items[i]
    return tuple(items)


def schematic_example_labels(k: int) -> Tuple[str, ...]:
    """Label-free worked-example placeholders: ``("<label_1>", ..., "<label_k>")``.

    Successor of the old label-bearing example (native_finalization.py:52,
    which sliced the first K real candidates into a submittable answer).
    Placeholders never coincide with any real candidate label and are
    submission-invalid by construction (see SCHEMATIC_LABEL_PATTERN).
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be an int >= 1")
    return tuple(f"<label_{i + 1}>" for i in range(k))


def is_schematic_label(label: str) -> bool:
    """True iff ``label`` is a schematic placeholder, never a real label."""
    return bool(SCHEMATIC_LABEL_PATTERN.match(label))
