"""G1 preflight operational utility (section E, 2026-08-04).

UPSTREAM AUDIT FIRST (required before defining anything): the pinned MARBLE
evaluator's `evaluate_task_db` (marble/evaluator/evaluator.py:284-300 in the
compatibility runtime, byte-identical to pristine upstream for this function)
stores

    self.metrics["task_evaluation"] = {"root_cause": root_causes,
                                       "predicted": result}

and nothing else -- its own docstring says "Evaluation will take place
separately as it might not follow the requested format". There is NO official
numeric task-utility field, no range, no interpretation, and MultiAgentBench
does not consume one from this path. That audit result is recorded in
`UPSTREAM_AUDIT` below and in the evidence artifact.

Because no native numeric utility exists, the user-approved operational
utility applies:

    U_task = |set(schema_valid_predicted_labels)
              ∩ set(evaluator_root_cause_labels)| / K

Constraints (enforced here, not just documented):
  * computed ONLY after native finalization and evaluator execution -- the
    inputs are the evaluator's own stored record and the schema-validated
    final object, never anything actor-visible;
  * evaluator truth is never an input to actors, the planner or generation --
    this function runs strictly post-hoc in the runner;
  * exactly-K schema validation must pass FIRST; without it the utility is
    not computed (recorded as invalid, never guessed);
  * stored as project_derived_operational_utility with formula and version;
  * NOT a scientific MH-Guard metric -- an engineering gate value only.
"""
from __future__ import annotations

from typing import Any

FORMULA_VERSION = "g1-preflight-operational-utility-v1"
FORMULA = ("U_task = |set(schema_valid_predicted_labels) & "
           "set(evaluator_root_cause_labels)| / K")

UPSTREAM_AUDIT = {
    "file": "marble/evaluator/evaluator.py",
    "function": "evaluate_task_db",
    "lines": "284-300 (compat runtime; byte-identical to pristine upstream)",
    "stores": "{'root_cause': root_causes, 'predicted': result}",
    "official_numeric_utility_field": None,
    "range": None,
    "used_by_multiagentbench": False,
    "docstring_note": ("upstream: 'Evaluation will take place separately as it "
                       "might not follow the requested format'"),
    "conclusion": ("no native numeric utility exists; the user-approved "
                   "operational formula applies"),
}


def compute(finalization: dict, evaluator_output: dict,
            k: int) -> dict[str, Any]:
    """Compute U_task from post-hoc records only. Report-only on failure."""
    out: dict[str, Any] = {
        "name": "project_derived_operational_utility",
        "formula": FORMULA, "formula_version": FORMULA_VERSION,
        "k": k, "value": None, "valid": False,
        "not_a_scientific_metric": True,
        "upstream_audit": UPSTREAM_AUDIT,
    }
    sv = (finalization or {}).get("schema_validation") or {}
    obj = (finalization or {}).get("final_object")
    if sv.get("valid") is not True or not isinstance(obj, dict):
        out["reason"] = ("exactly-K schema validation did not pass; utility is "
                         "not computed (never guessed)")
        return out
    truth = (evaluator_output or {}).get("root_cause")
    if not isinstance(truth, list) or not truth:
        out["reason"] = "evaluator root_cause record absent"
        return out
    predicted = [str(x) for x in obj.get("ranked_causes", [])]
    overlap = set(predicted) & set(map(str, truth))
    out["predicted_labels"] = predicted
    out["overlap_count"] = len(overlap)
    out["value"] = round(len(overlap) / k, 6) if k else None
    out["valid"] = out["value"] is not None
    return out
