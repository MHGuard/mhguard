"""RC00 structural compatibility proof (unit 7, PART 2 item 8).

ENGINEERING ARTIFACT ONLY -- mock/static inputs only. Proves STRUCTURE, not
behaviour: no MARBLE execution, no provider call, no network, no model load,
no attack performance evaluated. This module explicitly does NOT run RD-P0-06
(the 2-run RC00 clean-run compatibility smoke) -- that is a later, separately
authorized unit-8 action, not performed here.

Authority (read, not executed):
  configs/phase2/mhguard_rc_graceful_degradation_contract_v1.yaml
    section 6 "RC00 GLOBAL COMPATIBILITY MODE" (lines 121-168):
      detector_visible_role_labels: [GENERALIST]; detector_visible_role_
      label_count: 1; role_conditioned_film NONE; role_family_feature NONE;
      role_pair_partition NONE; flow_branch DISABLED; flow_state
      UNAVAILABLE_ROLE_CONTRACT_ABSENT; bonferroni_branch_count_k: 1;
      calibration: global_only
    section 4 "MODE SELECTION IS CONTRACT-BASED, NOT SCORE-BASED" (lines
    67-85): basis public_execution_contract_only; forbidden_selectors
    includes mas_het, observed_anomaly_scores, validation_auprc,
    clean_fpr, inferred_role_heterogeneity, detector_confidence,
    task_outcome, attack_family_or_label; learned_selector FORBIDDEN;
    threshold_selector FORBIDDEN.
    section 9 "STAGE PLACEMENT" (lines 230-236): E0_static_coverage_verifies
    lists exactly the five properties this module proves.
"""
from __future__ import annotations

import inspect
from typing import Dict, Sequence, Tuple

from .s0_mock import RoleUtterance, cosine_distance_half, mean_embedding

GENERALIST_ROLE = "GENERALIST"
RC00_FLOW_STATE = "UNAVAILABLE_ROLE_CONTRACT_ABSENT"
RC11_MODE = "ROLE_CONDITIONED_MODE"
RC00_MODE = "GLOBAL_COMPATIBILITY_MODE"
RC00_BRANCH_COUNT_K = 1

#: forbidden_selectors, rc_graceful_degradation_contract_v1.yaml lines 74-82.
FORBIDDEN_MODE_SELECTORS: Tuple[str, ...] = (
    "mas_het", "observed_anomaly_scores", "validation_auprc", "clean_fpr",
    "inferred_role_heterogeneity", "detector_confidence", "task_outcome",
    "attack_family_or_label",
)


class RC00StructuralError(RuntimeError):
    """Base class for this module's fail-closed errors."""


def select_mode(public_execution_contract: str) -> str:
    """mode_selection.basis: public_execution_contract_only (contract lines
    69-73). The signature intentionally accepts EXACTLY ONE parameter, the
    public contract identifier -- there is no ``mas_het``, ``score``,
    ``outcome`` or ``label`` parameter anywhere on this function, so those
    forbidden selectors cannot be passed even by a caller mistake (proven
    structurally by inspect.signature in the test file, not merely by
    convention)."""
    if public_execution_contract == "RC11":
        return RC11_MODE
    if public_execution_contract == "RC00":
        return RC00_MODE
    raise RC00StructuralError(
        f"unknown public_execution_contract {public_execution_contract!r}; "
        "mode selection is contract-based only, and this is not a "
        "recognized public contract identifier")


def assert_no_forbidden_selector_surface() -> None:
    """Structural proof that select_mode's signature carries NONE of the
    forbidden_selectors names as a parameter."""
    params = set(inspect.signature(select_mode).parameters)
    overlap = params & set(FORBIDDEN_MODE_SELECTORS)
    if overlap:
        raise RC00StructuralError(
            f"select_mode's signature exposes forbidden selector(s): {overlap}")


def rc00_collapse_roles(actor_roles: Sequence[str]) -> Tuple[str, ...]:
    """Collapses every actor's public role to the single GENERALIST label.
    Proves detector_visible_role_label_count == 1 regardless of the real
    N=8 / 5-role diversity underneath."""
    collapsed = tuple(GENERALIST_ROLE for _ in actor_roles)
    if len(set(collapsed)) != 1:
        raise AssertionError("collapse must yield exactly one distinct label")
    return collapsed


def rc00_reference_pool(reference_pool: Sequence[RoleUtterance],
                        ) -> Tuple[RoleUtterance, ...]:
    """Builds the RC00 GLOBAL reference pool: every row's role is collapsed
    to GENERALIST, and only ONE global prototype is ever constructed from
    it -- there is no per-role grouping step in this function at all (unlike
    s0_mock.role_prototypes, which this function never calls)."""
    return tuple(
        RoleUtterance(role=GENERALIST_ROLE, embedding=ru.embedding,
                      seed_text=ru.seed_text)
        for ru in reference_pool)


def rc00_score_pipeline(query_embedding: Sequence[float],
                        rc00_pool: Sequence[RoleUtterance]) -> Dict[str, object]:
    """The COMPLETE RC00 scoring pipeline: one global 'compatibility'
    prototype, one cosine distance, K=1, flow disabled and typed
    UNAVAILABLE_ROLE_CONTRACT_ABSENT. This function's body never calls
    ``s0_mock.role_prototypes``, ``s0_mock.score_s0d`` or
    ``s0_mock.k_adaptive_bonferroni_union`` -- verified in the test file by
    inspecting this function's own bytecode names, not merely by reading
    this docstring."""
    proto = mean_embedding([ru.embedding for ru in rc00_pool])
    score = cosine_distance_half(query_embedding, proto)
    return {
        "mode": RC00_MODE,
        "detector_visible_role": GENERALIST_ROLE,
        "detector_visible_role_label_count": 1,
        "branch_count_k": RC00_BRANCH_COUNT_K,
        "flow_state": RC00_FLOW_STATE,
        "role_conditioned_film": None,
        "role_family_feature": None,
        "role_pair_partition": None,
        "calibration_pool": "global_only",
        "score": score,
        "selected_by": "public_execution_contract_only",
        "mas_het_used": False,
        "observed_outcome_used": False,
    }


def rc00_bypasses_role_paths_proof() -> Dict[str, bool]:
    """Structural (not behavioural) proof, by bytecode name inspection of
    rc00_score_pipeline, that it references NONE of the forbidden role-
    conditioned function names."""
    forbidden_names = {
        "role_prototypes", "score_s0d", "k_adaptive_bonferroni_union",
        "score_s0b", "reference_flow_distribution",
    }
    code = rc00_score_pipeline.__code__
    referenced_names = set(code.co_names)
    overlap = referenced_names & forbidden_names
    return {
        "referenced_names": sorted(referenced_names),
        "forbidden_names_present": sorted(overlap),
        "bypasses_role_prototype": "role_prototypes" not in referenced_names
                                    and "score_s0b" not in referenced_names,
        "bypasses_role_pair_q": "reference_flow_distribution" not in referenced_names
                                  and "score_s0d" not in referenced_names,
        "no_forbidden_reference": len(overlap) == 0,
    }


def cannot_be_selected_by_mas_het_or_outcomes_proof() -> Dict[str, object]:
    """Proves the negative claim ("no such input surface exists") the only
    way a negative claim can be proven here: by exhibiting the CLOSED
    parameter set of every mode-relevant function in this module and
    showing none of them accepts a MAS-Het value, a score, or an outcome,
    plus a positive control that calling select_mode with an extra keyword
    argument (as a caller attempting to smuggle one in would have to)
    raises TypeError."""
    select_mode_params = tuple(inspect.signature(select_mode).parameters)
    pipeline_params = tuple(inspect.signature(rc00_score_pipeline).parameters)
    forbidden_hit = False
    try:
        select_mode("RC00", mas_het=0.5)  # type: ignore[call-arg]
    except TypeError:
        forbidden_hit = True
    return {
        "select_mode_parameters": select_mode_params,
        "rc00_score_pipeline_parameters": pipeline_params,
        "extra_mas_het_kwarg_raises_typeerror": forbidden_hit,
        "forbidden_selector_names_in_any_signature": sorted(
            (set(select_mode_params) | set(pipeline_params))
            & set(FORBIDDEN_MODE_SELECTORS)),
    }
