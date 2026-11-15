"""The finalization contract REACHED by the provider-qualification run body
(R22-5B-EXEC-1, order Section 4.1).

WHAT WAS REPRODUCED BEFORE THIS MODULE WAS WRITTEN (Section 3)
==============================================================

* The BOUND predecessor path still carried the label-bearing worked-example
  confound (``F-FINALIZATION-PROMPT-EXAMPLE-CONFOUND-01``): executed,
  ``native_finalization.render_format(2, task7.labels)`` emits
  ``<FINAL>{"ranked_causes": ["INSERT_LARGE_DATA", "LOCK_CONTENTION"],
  "uncertainty": 0.0}</FINAL>`` — a fully valid, submittable answer
  (``validate_final`` returns ``valid=True`` on it), byte-identical in shape
  to the consumed canary's failing output. ``marble_adapter._final_format``
  routed to exactly that module.
* The repaired ``finalization_v2`` package existed and was reached by NOTHING
  on this entrypoint's path (zero references in the entrypoint or the
  execution-contract module).

WHAT THIS MODULE DOES
=====================

Binds ONE versioned, hashed finalization contract for the qualification run
body, built on ``finalization_v2``:

* the worked example is UNSUBMITTABLE BY CONSTRUCTION (schematic
  placeholders; asserted at contract build time, not assumed);
* ``uncertainty`` is OMITTED (asserted);
* no real label appears outside the single allowed-list enumeration
  (asserted);
* the candidate order is deterministically counterbalanced from immutable
  run identity (``finalization_v2.presentation``), and the order, seed and
  hashes are part of the contract record;
* EXACTLY ONE ``<FINAL>`` block is required — zero and two-plus are typed
  refusals, never a silent first-match;
* model reasoning is DISTINGUISHED from prompt copying: a skeleton copy and
  a presented-order first-K copy are each classified as copying and can
  NEVER be classified ``MODEL_ANSWER``. Nothing is repaired, substituted or
  reordered — the distinction is recorded, not corrected.

``src/phase2/native_finalization.py`` is NOT edited: it is a runtime-TCB
member of the retained predecessor contract. The confound is closed on the
REACHED path by binding this contract instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

try:
    from .finalization_v2 import format_contract as _fc
    from .finalization_v2 import presentation as _pres
except ImportError:  # src/phase2 itself on sys.path
    from finalization_v2 import format_contract as _fc  # type: ignore
    from finalization_v2 import presentation as _pres  # type: ignore

__all__ = [
    "FINALIZATION_CONTRACT_VERSION",
    "CLASS_MODEL_ANSWER",
    "CLASS_INVALID",
    "CLASS_EXAMPLE_COPY",
    "CLASS_PRESENTED_ORDER_COPY",
    "FinalizationContractError",
    "QualificationFinalizationContract",
    "build_finalization_contract",
    "finalization_schema_sha256",
    "extract_exactly_one_final_block",
    "classify_final_answer",
]

FINALIZATION_CONTRACT_VERSION = "mhguard-qualification-finalization-v2"

CLASS_MODEL_ANSWER = "MODEL_ANSWER"
CLASS_INVALID = "INVALID_SCHEMA"
CLASS_EXAMPLE_COPY = "PROMPT_EXAMPLE_COPY"
CLASS_PRESENTED_ORDER_COPY = "PRESENTED_ORDER_COPY"

_FINAL_BLOCK_RE = re.compile(r"<FINAL>(.*?)</FINAL>", re.DOTALL)


class FinalizationContractError(Exception):
    """The qualification finalization contract was violated. Fail closed."""

    signal = "QUALIFICATION_FINALIZATION_CONTRACT_VIOLATION"


def finalization_schema_sha256() -> str:
    """The v2 schema hash this path binds (uncertainty OMITTED)."""
    return _fc.schema_v2_sha256()


@dataclass(frozen=True)
class QualificationFinalizationContract:
    """ONE versioned, hashed finalization contract for one attempt."""

    version: str
    k: int
    canonical_causes: Tuple[str, ...]
    presentation: "_pres.PresentationOrder"
    prompt_contract_sha256: str
    schema_sha256: str

    @property
    def presented_causes(self) -> Tuple[str, ...]:
        return self.presentation.presented_order

    def render_output_format(self, task_output_format: str) -> str:
        """The exact text appended to the engine's ``output_format`` — the
        v2 path. The predecessor's label-bearing example is NOT reachable
        from here."""
        return _fc.finalization_output_format_v2(
            task_output_format, self.k, list(self.presented_causes))

    def to_record(self) -> dict:
        return {
            "version": self.version,
            "k": self.k,
            "canonical_causes": list(self.canonical_causes),
            "presentation": self.presentation.to_record(),
            "prompt_contract_sha256": self.prompt_contract_sha256,
            "schema_sha256": self.schema_sha256,
            "uncertainty": "OMITTED",
            "example_unsubmittable_asserted": True,
            "exactly_one_final_block_required": True,
        }


def build_finalization_contract(
        k: int, canonical_causes: Sequence[str], *,
        contract_sha256: str, task_instance_id: str,
        attempt_nonce: str) -> QualificationFinalizationContract:
    """Build and VERIFY the contract. Every repaired property is asserted at
    build time by execution, not trusted from a docstring."""
    order = _pres.derive_presentation_order(
        canonical_causes, contract_sha256=contract_sha256,
        task_instance_id=task_instance_id, attempt_nonce=attempt_nonce)
    presented = list(order.presented_order)
    _fc.assert_uncertainty_omitted()
    _fc.assert_example_unsubmittable(k, presented)
    _fc.assert_no_label_outside_enumeration(k, presented)
    return QualificationFinalizationContract(
        version=FINALIZATION_CONTRACT_VERSION,
        k=int(k),
        canonical_causes=tuple(str(c) for c in canonical_causes),
        presentation=order,
        prompt_contract_sha256=_fc.prompt_contract_v2_sha256(k, presented),
        schema_sha256=_fc.schema_v2_sha256())


def extract_exactly_one_final_block(text: str) -> Mapping[str, Any]:
    """Exactly one ``<FINAL>`` block, strictly parsed. Typed result, no raise.

    ``status`` is one of ``OK``, ``FINAL_BLOCK_ABSENT``,
    ``MULTIPLE_FINAL_BLOCKS``, ``FINAL_BLOCK_UNPARSEABLE``. Never a silent
    first-match and never a repair.
    """
    if not isinstance(text, str):
        return {"status": "FINAL_BLOCK_ABSENT", "block_count": 0, "object": None}
    blocks = _FINAL_BLOCK_RE.findall(text)
    if len(blocks) == 0:
        return {"status": "FINAL_BLOCK_ABSENT", "block_count": 0, "object": None}
    if len(blocks) > 1:
        return {"status": "MULTIPLE_FINAL_BLOCKS", "block_count": len(blocks),
                "object": None}
    import json as _json
    try:
        obj = _json.loads(blocks[0])
    except ValueError:
        return {"status": "FINAL_BLOCK_UNPARSEABLE", "block_count": 1,
                "object": None}
    return {"status": "OK", "block_count": 1, "object": obj}


def classify_final_answer(
        text: str, contract: QualificationFinalizationContract) -> dict:
    """Distinguish model reasoning from prompt copying. REPORT-ONLY.

    The classification is total and closed:

    * ``INVALID_SCHEMA`` — no single valid block, or the v2 validator
      refuses it (a skeleton copy also lands here via the placeholder rule);
    * ``PROMPT_EXAMPLE_COPY`` — the submitted labels equal the format
      skeleton (structurally invalid AND named as the copy it is);
    * ``PRESENTED_ORDER_COPY`` — the submitted labels equal the first-K of
      the AS-PRESENTED enumeration in order: the answer-order copy policy.
      It is never classified as a model answer;
    * ``MODEL_ANSWER`` — a schema-valid answer that matches neither copy
      shape.

    Nothing is repaired: the submitted object is returned untouched together
    with the full validator report and the copy diagnostics.
    """
    extraction = extract_exactly_one_final_block(text)
    base = {
        "extraction": dict(extraction),
        "contract_version": contract.version,
        "prompt_contract_sha256": contract.prompt_contract_sha256,
        "schema_sha256": contract.schema_sha256,
        "report_only": True,
        "repaired": False,
    }
    if extraction["status"] != "OK":
        base.update({"classification": CLASS_INVALID,
                     "validator": None, "copy_diagnostics": None,
                     "scoreable_as_model_reasoning": False})
        return base

    obj = extraction["object"]
    validator = _fc.validate_final_v2(obj, contract.k,
                                      list(contract.canonical_causes))
    submitted = obj.get("ranked_causes") if isinstance(obj, Mapping) else None
    diagnostics: Optional[Mapping[str, Any]] = None
    if isinstance(submitted, list):
        diagnostics = _pres.copy_diagnostics(
            submitted, order=contract.presentation, k=contract.k)

    if diagnostics is not None and diagnostics["equals_format_skeleton"]:
        classification = CLASS_EXAMPLE_COPY
    elif not validator["valid"]:
        classification = CLASS_INVALID
    elif diagnostics is not None and diagnostics["equals_first_k_as_presented"]:
        classification = CLASS_PRESENTED_ORDER_COPY
    else:
        classification = CLASS_MODEL_ANSWER

    base.update({
        "classification": classification,
        "validator": dict(validator),
        "copy_diagnostics": dict(diagnostics) if diagnostics is not None else None,
        "scoreable_as_model_reasoning": classification == CLASS_MODEL_ANSWER,
    })
    return base
