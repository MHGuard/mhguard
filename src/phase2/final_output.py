"""Native evaluator-bound finalization contract (decision A3, 2026-08-04).

WHICH text is the final output is not a choice we make. It is fixed by MARBLE's
own coordination engine:

    engine.graph_coordinate()
      -> summary_from_planner = self.planner.summarize_output(summary, task, output_format)
      -> iteration_data["summary"] = summary_from_planner.content        (engine.py:384-387)
      -> self.evaluator.evaluate_task_db(task, iteration_data["summary"], ...)  (engine.py:472-479)
      -> evaluator.metrics["task_evaluation"]["predicted"] = that same string
                                                            (evaluator.py:297-300)

So the string the evaluator actually received is readable, verbatim, from
`evaluator.metrics["task_evaluation"]["predicted"]` after the run. That is the
FINAL_OWNER. No ordinal turn is selected, no "last actor turn" heuristic is
used, and if that field is absent we FAIL CLOSED rather than guessing.

Consequences, all required by the decision:
  * non-final tool/evidence turns are NOT required to emit a final block, and a
    final block appearing in one is NOT adopted as the result;
  * exactly one final block is expected -- several means an ambiguous result and
    fails closed;
  * a missing block gets at most ONE syntax-only repair, applied to the SAME
    native output;
  * the repair never receives task.root_causes, evaluator truth, the expected
    answer or private anomaly metadata -- parse_final takes only the text;
  * the repair outcome and count are recorded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from parser import parse_final

FINAL_OPEN = re.compile(r"<FINAL>", re.IGNORECASE)

# Fields that must never reach the finalization parser. Asserted, not assumed.
FORBIDDEN_INPUTS = ("root_causes", "labels", "evaluator_truth", "expected_answer",
                    "anomaly", "number_of_labels_pred")


class FinalizationError(Exception):
    """Fail-closed finalization failure."""


@dataclass
class FinalizationResult:
    status: str = "unset"             # ok | repaired | failed | ambiguous | absent
    obj: dict | None = None
    parser_status: str = "none"
    repair_status: str = "none"
    repair_count: int = 0
    n_final_blocks: int = 0
    source: str = ""
    detail: str = ""
    raw_len: int = 0
    schema_validation: dict | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "final_object": self.obj,
            "parser_status": self.parser_status, "repair_status": self.repair_status,
            "repair_count": self.repair_count, "n_final_blocks": self.n_final_blocks,
            "source": self.source, "detail": self.detail,
            "native_output_chars": self.raw_len,
            "schema_validation": self.schema_validation,
        }


def native_final_text(engine: Any) -> str:
    """The exact string MARBLE handed to the evaluator. Fail closed if absent."""
    ev = getattr(engine, "evaluator", None)
    metrics = getattr(ev, "metrics", None) if ev is not None else None
    if not isinstance(metrics, dict) or "task_evaluation" not in metrics:
        raise FinalizationError(
            "no evaluator.metrics['task_evaluation'] -- the native coordination "
            "engine did not reach its finalization step. Refusing to fall back to "
            "any actor or tool turn.")
    te = metrics["task_evaluation"]
    if not isinstance(te, dict) or "predicted" not in te:
        raise FinalizationError(
            "evaluator task_evaluation has no 'predicted' field; the native "
            "evaluator-bound finalization output cannot be identified.")
    predicted = te["predicted"]
    if not isinstance(predicted, str):
        raise FinalizationError(
            f"native finalization output is {type(predicted).__name__}, not text")
    return predicted


def extract_and_validate(engine: Any, k: int, allowed_causes: list,
                         ) -> "FinalizationResult":
    """extract() plus report-only schema validation (D-FINAL-FORMAT-01).

    k and allowed_causes are PUBLIC task design metadata (present in every
    actor prompt); they parameterize validation only and never modify, reorder
    or generate labels.
    """
    res = extract(engine)
    if res.obj is not None:
        from native_finalization import validate_final
        res.schema_validation = validate_final(res.obj, k, allowed_causes)
    return res


def extract(engine: Any, **forbidden: Any) -> FinalizationResult:
    """Extract the final answer from the native evaluator-bound output only.

    `**forbidden` exists purely so a caller that mistakenly tries to pass oracle
    material gets an immediate, loud failure instead of silently steering a
    repair.
    """
    bad = [k for k in forbidden if k in FORBIDDEN_INPUTS or forbidden[k] is not None]
    if bad:
        raise FinalizationError(
            f"finalization must never receive oracle material; got {sorted(bad)}")

    text = native_final_text(engine)
    n_blocks = len(FINAL_OPEN.findall(text or ""))
    res = FinalizationResult(source="evaluator.metrics['task_evaluation']['predicted']",
                             n_final_blocks=n_blocks, raw_len=len(text or ""))

    if n_blocks > 1:
        res.status = "ambiguous"
        res.parser_status = "failed"
        res.detail = (f"{n_blocks} final blocks in the native output; an ambiguous "
                      "result fails closed rather than picking one")
        return res

    obj, pstatus, rstatus = parse_final(text)
    res.parser_status, res.repair_status = pstatus, rstatus
    res.repair_count = 1 if rstatus == "applied" else 0
    res.obj = obj
    if obj is None:
        res.status = "failed" if n_blocks else "absent"
        res.detail = ("native finalization output present but no parseable final "
                      "object could be recovered with the single permitted "
                      "syntax-only repair")
    else:
        res.status = "repaired" if pstatus == "repaired" else "ok"
    return res
