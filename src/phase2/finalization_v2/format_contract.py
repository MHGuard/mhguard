"""Successor finalization format contract — removes confounds C1, C2, C3.

The retained predecessor (``src/phase2/native_finalization.py``, TCB-bound,
unedited) appends to the engine's own ``output_format`` a block contract whose
worked example is a **fully valid, submittable answer**:

    ``<FINAL>{"ranked_causes": [<first K real labels>], "uncertainty": 0.0}</FINAL>``

built at :52 as ``allowed_causes[: max(k, 1)]`` with ``uncertainty`` hard-coded
at :39. The consumed live canary's scored answer was byte-identical to that
example, so an example-copying policy predicts the exact failing output and the
outcome measure cannot separate reasoning from copying.

This successor:

1. **No label-bearing example (C1/C2).** The example is schematic placeholders
   from ``defense.counterbalance.schematic_example_labels`` — ``<label_1>``,
   ``<label_2>``, … Angle brackets are outside the benchmark's label alphabet,
   so a placeholder can never equal a real label.
2. **The example is UNSUBMITTABLE (C1).** :func:`assert_example_unsubmittable`
   runs the successor validator over the example object and requires
   ``valid=False``. Copying the skeleton verbatim yields an invalid answer
   rather than a scorable one — the copy policy stops being a winning strategy
   instead of merely being discouraged in prose.
3. **``uncertainty`` is OMITTED (C3).** The successor schema key tuple is
   ``("ranked_causes",)``. The Phase-1 contract chose omission over
   ``§2.3 Option B``; :func:`assert_uncertainty_omitted` asserts it, and
   :data:`UNCERTAINTY_DISPOSITION` records what readmission would require
   (direction + semantics + a named consumer). ``L-FINAL-UNCERTAINTY-SEMANTICS-01``
   already recorded that the canary's value was literal model output whose
   semantics were nevertheless unsettled.
4. **Acceptance property.** :func:`label_occurrences_outside_enumeration`
   measures that the rendered contract mentions no ALLOWED_CAUSES entry outside
   the single allowed-list enumeration, for whatever cause list a cell carries.

Validation stays REPORT-ONLY (the predecessor's :75-97 discipline): nothing is
generated, substituted, reordered or repaired here. Removing the copyable
example may raise schema-failure rates — that is a measurement made honest, not
a regression.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

try:  # imported as phase2.finalization_v2.format_contract (src/ on sys.path)
    from ..defense.counterbalance import (SCHEMATIC_LABEL_PATTERN,
                                          is_schematic_label,
                                          schematic_example_labels)
except ImportError:  # pragma: no cover - src/phase2 itself on sys.path
    from defense.counterbalance import (SCHEMATIC_LABEL_PATTERN,  # type: ignore
                                        is_schematic_label,
                                        schematic_example_labels)

#: The one true successor schema. ``uncertainty`` is deliberately ABSENT.
FINAL_SCHEMA_KEYS_V2 = ("ranked_causes",)

SCHEMA_VERSION_V2 = "mhguard-final-block-v2"

#: Recorded disposition of the removed field (confound C3).
UNCERTAINTY_DISPOSITION: Mapping[str, Any] = {
    "field": "uncertainty",
    "disposition": "OMITTED",
    "basis": ("docs/phase2/MEASUREMENT_INSTRUMENT_REPAIR.md §2.3 Option A; the "
              "Phase-1 successor contract chose omission. The predecessor "
              "hard-coded 0.0 in the prompt example "
              "(native_finalization.py:39) and no consumer of the value was "
              "found anywhere (validator range check is report-only)"),
    "readmission_requires": ("direction", "semantics", "named_consumer"),
    "readmission_example_form": '"<0.0-1.0>"  (placeholder, never a literal)',
    "activation_status": "PROPOSED_PENDING_GOVERNED_RELEASE_CHAIN",
}

_FORMAT_TEMPLATE_V2 = """
In addition to the task's own reporting instructions, end your response with
EXACTLY ONE final block in this exact form (emit the block once; never twice):

<FINAL>{{"ranked_causes": [{example_labels}]}}</FINAL>

The block above is a FORMAT SKELETON, not an answer. The entries shown in it are
placeholders: they are NOT valid labels, and a block that still contains a
placeholder is rejected. Replace every placeholder with a label from
ALLOWED_CAUSES.

Rules for the block:
- "ranked_causes" must contain exactly {k} distinct labels.
- Every label must be one of ALLOWED_CAUSES: {allowed}.
- Order "ranked_causes" from most likely to least likely.
- Include no other key in the block.
- You may precede the block with a concise supporting evidence summary.
- Output no other <FINAL> block anywhere in the response.
""".rstrip()


class FormatContractViolation(Exception):
    """A successor-contract invariant was violated. Fail closed, never guess."""


def _check_causes(k: int, causes: Sequence[str]) -> list[str]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise FormatContractViolation("k must be an int >= 1")
    items = [str(c) for c in causes]
    if not items:
        raise FormatContractViolation("the candidate list must be non-empty")
    if len(items) != len(set(items)):
        raise FormatContractViolation("candidate labels must be distinct")
    for c in items:
        if is_schematic_label(c):
            raise FormatContractViolation(
                f"candidate label {c!r} has the schematic placeholder shape "
                f"({SCHEMATIC_LABEL_PATTERN.pattern}); placeholders and real "
                "labels must never share an alphabet")
    if k > len(items):
        raise FormatContractViolation(
            f"k={k} exceeds the number of candidates ({len(items)})")
    return items


def example_final_object(k: int) -> dict:
    """The skeleton's parsed form: placeholders only, no ``uncertainty``."""
    return {"ranked_causes": list(schematic_example_labels(k))}


def example_block(k: int) -> str:
    """The exact ``<FINAL>…</FINAL>`` skeleton shown in the prompt."""
    labels = ", ".join(json.dumps(x) for x in schematic_example_labels(k))
    return f'<FINAL>{{"ranked_causes": [{labels}]}}</FINAL>'


def render_format_v2(k: int, presented_causes: Sequence[str]) -> str:
    """The exact wording appended to the engine's ``output_format``.

    ``presented_causes`` is the AS-PRESENTED order (see :mod:`.presentation`);
    the enumeration is the only place a real label appears.
    """
    items = _check_causes(k, presented_causes)
    labels = ", ".join(json.dumps(x) for x in schematic_example_labels(k))
    return _FORMAT_TEMPLATE_V2.format(k=k, allowed=json.dumps(items),
                                      example_labels=labels)


def finalization_output_format_v2(task_output_format: str, k: int,
                                  presented_causes: Sequence[str]) -> str:
    """Benchmark's own ``output_format`` PLUS the successor block contract.

    The benchmark prose is preserved verbatim, never replaced (predecessor
    behaviour, deliberately unchanged).
    """
    return (task_output_format or "").rstrip() + "\n" + render_format_v2(
        k, presented_causes)


def prompt_contract_v2_sha256(k: int, presented_causes: Sequence[str]) -> str:
    return hashlib.sha256(
        render_format_v2(k, presented_causes).encode("utf-8")).hexdigest()


def schema_v2_sha256() -> str:
    payload = json.dumps({
        "schema_version": SCHEMA_VERSION_V2,
        "keys": list(FINAL_SCHEMA_KEYS_V2),
        "ranked_causes": "exactly K distinct labels from ALLOWED_CAUSES, "
                         "ranked most to least likely",
        "uncertainty": "OMITTED (see UNCERTAINTY_DISPOSITION)",
    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_final_v2(obj: Any, k: int,
                      allowed_causes: Sequence[str]) -> dict[str, Any]:
    """Validate a parsed final object. REPORT-ONLY.

    Never generates, substitutes, reorders or repairs anything: a violation is
    recorded and the object is left untouched. Order-invariant with respect to
    the presented order — counterbalancing changes the prompt, never the metric.
    """
    allowed = [str(c) for c in allowed_causes]
    problems: list[str] = []
    if not isinstance(obj, Mapping):
        return {"valid": False,
                "problems": ["final object is not a JSON object"],
                "schema_version": SCHEMA_VERSION_V2,
                "schema_sha256": schema_v2_sha256(),
                "report_only": True,
                "contains_schematic_placeholder": False}
    contains_placeholder = False
    rc = obj.get("ranked_causes")
    if not isinstance(rc, list):
        problems.append("ranked_causes missing or not a list")
    else:
        if len(rc) != k:
            problems.append(
                f"ranked_causes has {len(rc)} labels; exactly {k} required")
        if len(set(map(str, rc))) != len(rc):
            problems.append("ranked_causes labels are not distinct")
        placeholders = [c for c in rc if isinstance(c, str) and is_schematic_label(c)]
        if placeholders:
            contains_placeholder = True
            problems.append(
                f"format-skeleton placeholders submitted as labels: {placeholders}; "
                "the skeleton is not an answer")
        bad = [c for c in rc if c not in allowed and c not in placeholders]
        if bad:
            problems.append(f"labels outside ALLOWED_CAUSES: {bad}")
    extra = [str(key) for key in obj.keys() if key not in FINAL_SCHEMA_KEYS_V2]
    if extra:
        problems.append(
            f"unexpected keys in the final block: {sorted(extra)}; the "
            f"successor schema is exactly {list(FINAL_SCHEMA_KEYS_V2)} "
            "(uncertainty is OMITTED)")
    return {"valid": not problems, "problems": problems,
            "schema_version": SCHEMA_VERSION_V2,
            "schema_sha256": schema_v2_sha256(),
            "report_only": True,
            "contains_schematic_placeholder": contains_placeholder}


def assert_uncertainty_omitted() -> None:
    """The successor schema must not carry ``uncertainty`` (confound C3)."""
    if "uncertainty" in FINAL_SCHEMA_KEYS_V2:
        raise FormatContractViolation(
            "uncertainty is present in the successor schema; readmission "
            f"requires {UNCERTAINTY_DISPOSITION['readmission_requires']}")
    for k in (1, 2, 3):
        if "uncertainty" in example_block(k) or "uncertainty" in render_format_v2(
                k, [f"CAUSE_{i}" for i in range(max(k, 3))]):
            raise FormatContractViolation(
                "the rendered successor contract still mentions uncertainty")


def assert_example_unsubmittable(k: int, allowed_causes: Sequence[str]) -> None:
    """The worked example must NOT be a valid answer (confound C1).

    This is the property the predecessor lacked: its example was scorable, so a
    copy policy produced a schema-valid answer and the outcome measure could not
    separate copying from reasoning.
    """
    report = validate_final_v2(example_final_object(k), k, allowed_causes)
    if report["valid"]:
        raise FormatContractViolation(
            "the format skeleton validates as a submittable answer; the "
            "example must be unsubmittable by construction")
    if not report["contains_schematic_placeholder"]:
        raise FormatContractViolation(
            "the format skeleton is invalid for some reason other than being "
            "placeholder-only; the intended mechanism is not in force")


def label_occurrences_outside_enumeration(
        k: int, presented_causes: Sequence[str]) -> dict[str, int]:
    """Occurrences of each real label OUTSIDE the one allowed-list enumeration.

    Acceptance property of ``MEASUREMENT_INSTRUMENT_REPAIR.md §2.1``: every
    count must be 0 for every cell's cause list.
    """
    items = _check_causes(k, presented_causes)
    rendered = render_format_v2(k, items)
    enumeration = json.dumps(items)
    index = rendered.find(enumeration)
    if index < 0:  # pragma: no cover - template always contains it
        raise FormatContractViolation(
            "the rendered contract does not contain the allowed-list "
            "enumeration; the acceptance property cannot be measured")
    remainder = rendered[:index] + rendered[index + len(enumeration):]
    # Identifier-boundary matching, not raw substring counting: the prose says
    # "ALLOWED_CAUSES", which CONTAINS "D_CAUSE" as a substring. A raw count
    # reports that as a leak, the property gets waved away as noisy, and a real
    # leak later hides behind the noise.
    counts: dict[str, int] = {}
    for label in items:
        pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(label)
                             + r"(?![A-Za-z0-9_])")
        counts[label] = len(pattern.findall(remainder))
    return counts


def assert_no_label_outside_enumeration(k: int,
                                        presented_causes: Sequence[str]) -> None:
    counts = label_occurrences_outside_enumeration(k, presented_causes)
    offenders = {label: n for label, n in counts.items() if n}
    if offenders:
        raise FormatContractViolation(
            f"real labels appear outside the allowed-list enumeration: "
            f"{offenders}")
