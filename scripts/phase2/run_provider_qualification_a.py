#!/usr/bin/env python3
"""Protocol-A provider qualification entrypoint (R22-5B1 closure item C3;
run body and lifecycle implemented in R22-5B-EXEC-1).

WHY A NEW FILE RATHER THAN A FLAG ON THE EXISTING RUNNER
=========================================================

``scripts/phase2/run_canary_a_successor.py`` is bound THREE times over --
EXECUTION_TCB member, source-freeze executable, and the release entrypoint --
so adding a ``--provider`` or ``--qualify`` flag to it would move a hash that
three separate contracts pin, and would couple every future iteration of
provider qualification to the mock successor's release chain. This entrypoint is
therefore SEPARATE and deliberately UNBOUND: creating and iterating on it cannot
make successor ``32f5c338...`` stale, and it carries its own gate rather than
borrowing ``ALLOW_CANARY_A_INTEGRATION``, which belongs to the mock successor.

WHAT PROTOCOL A IS
==================

    ONE provider-backed MARBLE cell execution
      -> ONE immutable source stream
         -> collector-OFF local projection
         -> collector-ON  local projection

"One provider-backed execution" does **not** mean one API request. The
preregistered call envelope for this cell is a sequence of generation requests
across several call classes (the cost envelope records 37 minimum / 43 expected
/ 241 single-execution ceiling). What it means is that OFF and ON do **not**
each perform their own independent provider-backed execution: both projections
are computed locally from the SAME recorded stream. That is the whole point --
it is what makes the OFF/ON comparison a test of the collector's passivity
rather than a test of provider determinism, which nobody has established and
this protocol does not assume.

Protocol B (two live executions) is FORBIDDEN for the first qualification.

WHAT THE PASSIVITY VERDICT COMPARES
===================================

Exact OFF/ON equality on four dimensions, and the absolute level of none of
them:

1. the ordered provider-request-payload byte stream;
2. the immutable provider-response / source-stream bytes;
3. the generation-call count and call-class sequence;
4. the task-utility bytes.

Utility LEVEL is ``RECORDED_DIAGNOSTIC_NOT_PASSIVITY_GATE`` for this cell.
``utility_OFF != utility_ON`` is ``PASSIVITY_FAIL``; utility that is
unavailable, unparsable or not independently recomputable is
``PASSIVITY_NOT_INDEPENDENTLY_VERIFIABLE``. The historical absolute threshold
``utility >= 0.50`` is neither deleted nor globally weakened -- it simply does
not decide passivity here. That distinction matters at task 7 specifically,
where measured ``|root_causes| == 1`` against ``K == 2`` makes ``U_task`` a
binary ``{0.0, 0.5}`` quantity, so a perfect answer passes the historical gate
with a margin of exactly zero.

STATUS (R22-5B-EXEC-1, stated honestly)
=======================================

**THIS ENTRYPOINT HAS NEVER RUN.** No provider request, no MARBLE execution,
no Docker operation and no model load has ever been performed by it. What
changed in R22-5B-EXEC-1: the run body EXISTS now -- the ratified ordering
(gate -> attempt identity -> budget -> lifecycle -> provider -> consume
exactly once -> one cell -> immutable stream -> OFF/ON projections ->
passivity -> finalize) is implemented instead of ending in the historical
``QualificationRunBodyNotImplemented`` sentinel. Execution nevertheless
REMAINS DENIED today, for four independent reasons, each sufficient:

1. the seven-condition gate is unmet (no ACTIVE provider candidate, no
   execution approval, split successor v3 RATIFIED_NOT_ACTIVE);
2. the CLI injects NO HTTP client (there is no implicit network client);
3. the CLI injects NO cell executor (the MARBLE composition is injected by
   an approved execution at its own site, exactly like the HTTP client);
4. ``ALLOW_PROVIDER_QUALIFICATION_A`` is set nowhere.

The R22-5B1 candidate chain still claims ``NOT_IMPLEMENTED`` for the run
body; after this source change that claim is STALE BY DESIGN and the
candidate MUST be rebuilt (a separate, later step on the integrated HEAD)
before any activation review.

FINALIZATION (R22-5B-EXEC-1, Section 4.1)
=========================================

The finalization contract REACHED by this run body is
``src/phase2/qualification_finalization.py`` -- the ``finalization_v2``
successor: schematic unsubmittable example, ``uncertainty`` omitted, exactly
one ``<FINAL>`` block, deterministic counterbalanced candidate order, and a
reasoning-vs-copying classification. The predecessor
``native_finalization.py`` (label-bearing worked example,
``F-FINALIZATION-PROMPT-EXAMPLE-CONFOUND-01``) is RETAINED byte-identical for
the consumed canary's comparability and is NOT reachable from this
entrypoint.

ACTIVE TASK-SPLIT AUTHORITY (R22-5B-SPLIT-ACTIVE-PROVIDER-CANDIDATE-REBUILD-V1)
==============================================================================

Condition 3 of the execution gate is now resolved through EXACTLY ONE
active-state authority: ``task_split_active_contract.resolve_active_task_split``
(the selector -> release -> activation contract -> independent review ->
immutable split chain, every binding recomputed from bytes and from the bound
source commit). The immutable split document's OWN status field stays
``RATIFIED_NOT_ACTIVE`` by design (D-SPLIT-ACTIVATION-SEPARATION-01: content
and state are separated) and is NEVER consulted as activation state here. The
predecessor inactive-state resolver of ``split_successor_v3`` (which read the
in-file status and therefore reported NOT_ACTIVE forever after selector-based
activation -- limitation L-PROVIDER-GATE-PREDECESSOR-RESOLVER-01) is no longer
called by this production path; ``split_successor_v3`` is used ONLY as the
strict immutable-content parser the active chain itself binds. Reason 1 of the
four denial reasons above therefore reads, today: no ACTIVE provider candidate
and no execution approval (the split condition is satisfied through the active
chain). Reasons 2-4 are unchanged. The Task-7 qualification output is
``OPERATIONAL_QUALIFICATION_ONLY`` and is ineligible for every fitting,
reference, calibration, monitoring, dev, lockbox, reserve, sealed or other
scientific pool; task 7 is measured to be in the active split's exclusion set
(home ``excluded``) and this is recorded, not assumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "phase2"))

# R22-5B1-J2 (UD-K2): the seven-condition execution gate is a PRODUCTION
# dependency of this entrypoint. It is imported at module level so the
# dependency is visible to the closure derivation and to the import probe;
# importing it constructs nothing, reads no environment and performs no I/O.
import provider_execution_contract as PEC  # noqa: E402

# R22-5B-EXEC-1: the strict v3 split resolver, the attempt lifecycle /
# consume / generation-seed contract, the v2-successor finalization binding
# and the Protocol-A run-body primitives are PRODUCTION dependencies too,
# imported at module level for the same closure-visibility reason. None of
# them performs I/O at import time.
import task_split_v4_contract as TS4  # noqa: E402  (Split v4: ONE content+state interface; no v3 fallback)
import qualification_lifecycle as QL  # noqa: E402
import qualification_finalization as QF  # noqa: E402
import protocol_a_run_body as PRB  # noqa: E402
#: R22-5F. The communication model this entrypoint's stream declares. Imported
#: by NAME from the collector's own module so the declaration can never drift
#: from the contract the writer dispatches on.
from mhguard.data_pipeline.canonical_v3_writer import (  # noqa: E402
    COMMUNICATION_MODEL_PER_TARGET as CV3W_PER_TARGET)

MODE_DESCRIBE_ONLY = "DESCRIBE_ONLY_NO_WRITE"
MODE_ELIGIBILITY_CHECK = "QUALIFICATION_ELIGIBILITY_CHECK"
MODE_RUN_CAPABLE = "RUN_CAPABLE"

#: This entrypoint's OWN gate. Deliberately NOT ALLOW_CANARY_A_INTEGRATION,
#: which belongs to the mock successor. It is set nowhere in this repository
#: and setting it is a user decision, not a default.
ALLOW_ENV = "ALLOW_PROVIDER_QUALIFICATION_A"

QUALIFICATION_TASK_ID = 7
QUALIFICATION_ARM = "RC00"
QUALIFICATION_CELL = "task7-RC00"
QUALIFICATION_N_AGENTS = 5
QUALIFICATION_PURPOSE = "COLLECTOR_PASSIVITY_QUALIFICATION_ONLY"

#: R22-5B-EXEC-1 (Section 4.4): the generation seed bound into the attempt
#: identity. Value 0 continues the historical preflight generation_seed
#: convention (RD-P0-03 records the same convention for the later E stage).
#: It is a PAIRING IDENTITY, never a determinism claim: whether the provider
#: request can carry it is decided by INSPECTING the profile
#: (``qualification_lifecycle.provider_seed_support``), and an ignored seed
#: is never sent and never recorded as passed.
QUALIFICATION_GENERATION_SEED = 0

TASK7_CONTRACT_REL = "configs/phase2/task7_rc00_qualification_contract_v1.json"

#: Ratified upper bound on coordination iterations
#: (configs/phase2/mhguard_final_scientific_execution_contract_v1.yaml
#: sequential_alarm.max_supported_coordination_iterations). Used ONLY to
#: range-check a caller-supplied episode's configured maximum; it is not a
#: required executed count.
MAX_SUPPORTED_COORDINATION_ITERATIONS = 5

# --------------------------------------------------------------------------
# Provider binding OWNED BY THIS PATH (R22-5B1-J, Section-5 items C and D)
# --------------------------------------------------------------------------
#: The ONE profile this path may construct, by id, through the fail-closed
#: factory. The provider CLASS is chosen by the validated profile, never by an
#: import literal here, and the exact dated snapshot is REQUIRED of the factory
#: rather than trusted from the registry.
QUALIFICATION_PROFILE_ID = "scientific_main_gpt4omini"
QUALIFICATION_PROVIDER = "openai"
QUALIFICATION_MODEL_SNAPSHOT = "gpt-4o-mini-2024-07-18"

#: R22-5B-EXEC-1 (Section 4.5) introduced the STRICT v3 content parser
#: (``src/phase2/split_successor_v3.py``: task-level grouping, sealed
#: sentinel discipline, same-regime-pair confinement). R22-5B-SPLIT-ACTIVE-
#: PROVIDER-CANDIDATE-REBUILD-V1: the ACTIVATION STATE of that immutable
#: content is resolved through the dedicated active contract ONLY
#: (``src/phase2/task_split_active_contract.py``), never through the split
#: file's own status field, which stays RATIFIED_NOT_ACTIVE by design. The
#: state required by condition 3 is ACTIVE with independent review PASS,
#: both recomputed by the active resolver from bytes and the bound source
#: commit. v2 (``configs/phase2/task_split_successor_v2.json``) is RETAINED
#: byte-identical as the historical predecessor.
SPLIT_SUCCESSOR_REL = TS4.SPLIT_V4_REL
SPLIT_SUCCESSOR_REQUIRED_STATE = "SPLIT_V4_ACTIVE"
SPLIT_SUCCESSOR_REQUIRED_INDEPENDENT_REVIEW = "PENDING_WP4_REVIEW"
#: The ONE active-state authority of this production path (Split v4: content
#: and state through the SAME coherent interface; no v3 fallback of any kind).
ACTIVE_TASK_SPLIT_AUTHORITY = (
    "src/phase2/task_split_v4_contract.py resolve_active_task_split_v4")
ACTIVE_TASK_SPLIT_SELECTOR_REL = TS4.TASK_SPLIT_V4_ACTIVE_SELECTOR_REL
ACTIVE_TASK_SPLIT_CONTRACT_REL = TS4.SPLIT_V4_ACTIVATION_CONTRACT_REL
#: Predecessor resolvers/parsers. NONE is a state or content authority on
#: this production path any more; the v3 pair joined the not-consulted list
#: at WP2 (dual-path removal).
PREDECESSOR_INACTIVE_STATE_RESOLVERS_NOT_CONSULTED = (
    "split_successor_v3.resolve_split_successor_v3",
    "split_successor_v3.load_split_successor_v3",
    "task_split_active_contract.resolve_active_task_split",
    "provider_execution_contract.resolve_split_successor",
)
#: The legacy v1 split file. Its detector_train membership is MEASURED and
#: recorded for the record, but it is NOT the active contract: the active
#: split (v3 through the selector chain) supersedes it as the authority over
#: task 7's logical home.
LEGACY_V1_SPLIT_REL = PEC.ACTIVE_SPLIT_REL
#: The qualification output's disposition. It is an OPERATIONAL passivity
#: qualification of the collector and is ineligible for EVERY pool.
QUALIFICATION_OUTPUT_DISPOSITION = "OPERATIONAL_QUALIFICATION_ONLY"
QUALIFICATION_OUTPUT_INELIGIBLE_FOR = (
    # Split v4 physical pools (the active vocabulary)
    "D_fit", "D_dev", "D_calibration", "D_test",
    # LEGACY names kept ONLY as prohibition targets (never active vocabulary)
    "D_partition", "D_reference", "D_clean_monitor", "D_preH_lockbox", "reserve",
    "detector_fit", "reference_fit", "calibration_fit", "threshold_fit",
    "scientific_effect_estimate", "hypothesis_support",
)
#: The qualification's output must NEVER enter any of these. No ad-hoc
#: exclusion is an authorised alternative to the successor activation.
#: LEGACY split names stay listed as prohibition targets only.
QUALIFICATION_OUTPUT_EXCLUDED_FROM_SPLITS = (
    "D_fit", "D_dev", "D_calibration", "D_test",
    "D_partition", "D_reference", "D_clean_monitor", "D_preH_lockbox", "reserve",
)
AD_HOC_SPLIT_EXCLUSION_AUTHORIZED = False

#: Identities that must NEVER appear in this path's provider request contract.
#: ``phase2-local-llama-3.1-8b`` is the MARBLE Config ``llm`` LABEL the adapter
#: writes; measured in the compat runtime, BaseAgent consumes that label only
#: as the ``llm_model`` argument of ``model_prompting`` and as the ``model``
#: argument of ``token_counter``, and the binding replaces BOTH
#: (``src/phase2/marble_adapter.py``, the ``model_prompting``/``token_counter``
#: patch block). Generation is dispatched through ``gen_client``. The label is
#: therefore not a provider binding for this path, and the test proves the
#: request contract built here carries none of these identities.
LOCAL_LLAMA_IDENTITIES_FORBIDDEN_IN_REQUEST = (
    "phase2-local-llama-3.1-8b",
    "meta-llama/Llama-3.1-8B-Instruct",
    "local_hf",
    "engineering_llama_candidates",
)

#: Written LAST, after every other artifact, so a manifest can never describe
#: an artifact set that does not exist.
REQUIRED_OUTPUTS = PRB.REQUIRED_OUTPUTS_IN_ORDER

PASSIVITY_DIMENSIONS = PRB.PASSIVITY_DIMENSIONS

QUALIFICATION_ESTABLISHES_NONE_OF = (
    "n8_main_parity",
    "rc11_role_critical_performance",
    "mhguard_detection_performance",
    "baseline_superiority",
    "scalability",
    "cross_n_robustness",
    "mas_het_trends",
    "heterophily_performance_claims",
    "task_competence",
)


class QualificationError(RuntimeError):
    """Base of the fail-closed family. Never raised directly."""

    signal = "PROVIDER_QUALIFICATION_ERROR"


class QualificationNotAuthorized(QualificationError):
    signal = "QUALIFICATION_NOT_AUTHORIZED"


class QualificationContractMissing(QualificationError):
    signal = "QUALIFICATION_CONTRACT_MISSING"


class QualificationIdentityMismatch(QualificationError):
    signal = "QUALIFICATION_IDENTITY_MISMATCH"


class QualificationTransportNotInjected(QualificationError):
    """No HTTP client / ledger was injected. There is no implicit default."""

    signal = "QUALIFICATION_TRANSPORT_NOT_INJECTED"


class QualificationCellExecutorNotInjected(QualificationError):
    """No cell executor was injected. The MARBLE cell composition is
    injected by an approved execution at its own site -- the same explicit
    discipline as the HTTP client -- and this revision's CLI injects none,
    so no output directory, ledger, lifecycle row, consume marker, provider
    or transport is created."""

    signal = "QUALIFICATION_CELL_EXECUTOR_NOT_INJECTED"


class QualificationOutputDirNotAbsolute(QualificationError):
    """A RELATIVE output directory was handed to run mode.

    R22-5M. ``run()`` holds its OWN reference to the output directory -- the
    budget ledger, ``source_stream.json`` and ``write_run_outputs`` all
    resolve through it -- while the cell executor must ``os.chdir`` into its
    workdir, because MARBLE resolves ``logs/app.log`` and the evaluator
    prompts relative to the process cwd at construction. The moment the
    executor chdirs, every relative path this function still holds points
    somewhere else. That is not hypothetical: attempt 1 died exactly there,
    reopening a relative ``budget_ledger.json`` AFTER ``lifecycle.consume()``
    and so burning the grant on an ENOENT.

    The dispatch site resolves the path, and continues to. This check exists
    because a caller that forgets to is a real single-operator mistake and
    the consequence is a spent attempt. It is refused BEFORE the first side
    effect and long before consume, and the path is deliberately NOT resolved
    silently against whatever the current working directory happens to be:
    guessing which directory the operator meant is how the wrong tree gets
    written.
    """

    signal = "QUALIFICATION_OUTPUT_DIR_NOT_ABSOLUTE"


class QualificationEpisodeSpecInvalid(QualificationError):
    """A caller-supplied EpisodeSpec is not internally consistent.

    Raised BEFORE the gate, before any provider-gate side effect and long
    before consume. It re-reads no contract and re-parses no manifest: it is
    a PURE self-consistency check of the binding that is about to become an
    executed episode, because an inconsistent binding would silently change
    what the paid episode means (wrong roster, wrong topology identity, a
    mask policy that is declared ON and wired to nothing).
    """

    signal = "QUALIFICATION_EPISODE_SPEC_INVALID"


def _split_authority_digest(active_split: Any) -> str:
    """The immutable split document's sha256, or a TYPED refusal.

    A NOT_ACTIVATED / REFUSED split resolution carries no ``immutable_split``
    row, and reading it raised a bare ``KeyError`` -- an untyped crash where
    the gate exists to produce a typed refusal, at three separate sites. The
    gate's own verdict is reported here, before any side effect."""
    record = getattr(active_split, "record", None) or {}
    row = record.get("immutable_split")
    if not isinstance(row, Mapping) or not row.get("sha256"):
        gate = getattr(active_split, "gate", None)
        raise QualificationNotAuthorized(
            "the ACTIVE task-split authority resolved no immutable split "
            f"document (state {getattr(gate, 'state', 'UNRESOLVED')!r}); an "
            "attempt identity is never built against an unresolved split. "
            f"{getattr(gate, 'detail', '')}"[:600])
    return str(row["sha256"])


def _grant_discriminator(identity: Any) -> Optional[str]:
    """The selected grant's OWN stable digest, not the attempt id.

    BLOCKER 2. The ledger used to copy ``attempt_id`` into ``grant_id``, so a
    replacement attempt and its original were indistinguishable from the
    approval's point of view. The grant's discriminator is a deterministic
    function of the approval payload the user actually wrote, which is the
    thing that authorises the run."""
    try:
        binding = identity.approval_binding
        if isinstance(binding, QL.ApprovalGrant):
            return binding.discriminator
        return QL.ApprovalGrant(**dict(binding)).discriminator
    except Exception:                                            # noqa: BLE001
        return None


def _terminal_counters(recorder: Any, ledger: Any, lifecycle: Any,
                       identity: Any, *, terminal_state: str,
                       consume_marker_path: Any = None) -> Dict[str, Any]:
    """Counters for a terminal attempt, DERIVED FROM THE REAL RECORDS.

    Nothing here is estimated and nothing defaults to a comfortable zero: the
    provider request count is the transport recorder's own, the settled cost
    is the durable ledger's own, and the consumed-grant identity is the
    lifecycle's own. Each is read defensively, because this runs on the
    failure path where any of them may itself be broken -- but a value that
    could not be read is reported as ``None`` (unknown), never as 0.
    """
    def _try(fn):
        try:
            return fn()
        except Exception:                                        # noqa: BLE001
            return None

    return {
        "terminal_state": terminal_state,
        # STARTED vs COMPLETED, never conflated. ``dispatch_count`` counts
        # RESPONSES; calling it the request count hides every request that
        # reached the provider and never came back -- exactly the failures
        # that matter after the grant is spent.
        "provider_requests_started": _try(
            lambda: int(recorder.provider_requests_started)),
        "provider_responses_completed": _try(
            lambda: int(recorder.provider_responses_completed)),
        # A STARTED REQUEST ALWAYS GETS A TERMINAL CLASS. ``started`` minus
        # ``completed`` used to name nothing; it now equals ``failed``, and
        # ``request_terminal_balance`` states that as a checked fact.
        "provider_requests_failed": _try(
            lambda: int(recorder.provider_requests_failed)),
        "request_terminal_balance": _try(
            lambda: recorder.request_terminal_balance()),
        "model_calls_started": _try(
            lambda: int(recorder.provider_requests_started)),
        "provider_request_count": _try(
            lambda: int(recorder.provider_requests_started)),
        "model_call_count": _try(
            lambda: int(recorder.provider_requests_started)),
        "first_dispatch_record_error": _try(
            lambda: getattr(recorder, "first_dispatch_callback_error", None)),
        # The DURABLE budget ledger is the authority on spend. ``None`` means
        # "could not be read", which is NOT the same fact as a real 0.00.
        "settled_cost_usd": _try(lambda: float(
            json.loads(Path(ledger.path).read_text("utf-8"))["settled_usd"])),
        # The ordinal lives in the identity's APPROVED-GRANT payload, which is
        # the grant the selector actually chose. ``identity.attempt_ordinal``
        # does not exist, so reading it silently produced ``None`` for a value
        # the approval document states exactly.
        "consumed_grant_attempt_ordinal": _try(
            lambda: int(identity.approval_payload()["attempt_ordinal"])),
        "selected_grant_approval_id": _try(
            lambda: str(identity.approval_payload()["approval_id"])),
        "selected_grant_discriminator": _try(
            lambda: _grant_discriminator(identity)),
        "consumed_attempt_id": _try(lambda: str(identity.attempt_id)),
        "lifecycle_state": _try(lambda: str(lifecycle.state())),
        "first_provider_dispatch_observed": _try(
            lambda: bool(recorder.first_dispatch_observed)),
        "consume_marker_path": (str(consume_marker_path)
                                if consume_marker_path else None),
        "counters_derived_from": "transport recorder + durable budget ledger "
                                 "+ attempt lifecycle (no estimate)",
    }


class QualificationGrantCellMismatch(QualificationError):
    """The approved grant does not name the exact scientific cell this episode
    is. Raised BEFORE the first side effect: no output directory, ledger,
    reservation, lifecycle row, consume marker or provider request exists.

    It re-raises the approval reader's own typed refusal so the caller sees
    ``P3_GRANT_NOT_CELL_BOUND`` / ``P3_GRANT_WRONG_CELL`` unchanged, while the
    batch boundary can classify it as the pre-consume refusal it is."""

    signal = "P3_GRANT_CELL_BINDING_REFUSED"


class QualificationPreparationFailed(QualificationError):
    """The PRE-CONSUME deterministic preparation failed.

    The optional two-phase seam (``RunSideEffects.cell_preparer``) does every
    deterministic thing a cell needs -- benchmark record and digest, K and
    labels, prompts and ACL, topology and roster, the real DBEnvironment and
    its readiness, and the attack / mask binding -- BEFORE the grant is
    consumed. A failure here is therefore a refusal, not a burnt attempt:
    the grant is NOT consumed, no consume marker is written, no provider
    request is made and no credential is read. The attempt lifecycle records
    FINISHED_FAIL honestly, exactly as any other pre-dispatch refusal does.
    """

    signal = "QUALIFICATION_PREPARATION_FAILED"


#: THE ONE MARBLE PARSER WHOSE FAILURE IS A MODEL-OUTPUT FACT, NOT A DEFECT.
#:
#: ``marble.engine.engine_planner.json_parse`` strips a ```json fence, then
#: falls back to the first "{" .. last "}", then to the whole string, and calls
#: json.loads. When the model returns something that is not JSON after all
#: that, it catches JSONDecodeError and re-raises a plain ValueError carrying
#: this exact sentence. That is a statement about ONE model response; it is not
#: evidence that the harness, the provider, the candidate or the environment is
#: broken, which is what a systemic pause exists to catch.
#:
#: MARBLE IS UPSTREAM AND IS NOT EDITED. The classification is made HERE, from
#: the exception that arrives, by structural provenance.
MARBLE_JSON_PARSE_MODULE = "marble.engine.engine_planner"
MARBLE_JSON_PARSE_FUNCTION = "json_parse"
MARBLE_JSON_PARSE_MESSAGE = "JSON parsing failed. Please check the input format."
MODEL_RESPONSE_JSON_PARSE_FAILED = "MODEL_RESPONSE_JSON_PARSE_FAILED"


def _raised_by_marble_json_parse(exc: BaseException) -> bool:
    """True only for the exact upstream planner JSON-parse failure.

    THREE INDEPENDENT CONDITIONS, ALL REQUIRED, so a message alone can never
    carry the classification:

      1. the exception is a ValueError that is NOT a JSONDecodeError -- that
         is the shape json_parse re-raises, and it distinguishes the wrapper
         from a raw json.loads failure anywhere else;
      2. its ``__cause__`` is a json.JSONDecodeError -- json_parse always
         chains the decoder error it caught, with ``raise ... from e``;
      3. its traceback contains a frame whose function is ``json_parse`` in a
         module file named ``engine_planner.py`` under a ``marble/engine``
         path -- the frame is the provenance, and no other module can forge it
         by choosing a message.

    The exact message is required IN ADDITION, by equality and never by
    substring, so that a future upstream ValueError raised from the same
    function for a different reason keeps the broad cause.
    """
    if not isinstance(exc, ValueError) or isinstance(exc, json.JSONDecodeError):
        return False
    if str(exc) != MARBLE_JSON_PARSE_MESSAGE:
        return False
    if not isinstance(getattr(exc, "__cause__", None), json.JSONDecodeError):
        return False
    tb = getattr(exc, "__traceback__", None)
    while tb is not None:
        code = tb.tb_frame.f_code
        filename = Path(code.co_filename)
        if (code.co_name == MARBLE_JSON_PARSE_FUNCTION
                and filename.name == "engine_planner.py"
                and filename.parent.name == "engine"
                and filename.parent.parent.name == "marble"):
            return True
        tb = tb.tb_next
    return False


def _post_dispatch_cause(exc: BaseException) -> str:
    """The technical-invalid cause for a post-consume, post-dispatch failure.

    Narrow by construction: the model-output cause is returned ONLY for the
    exact planner parse failure, walking the ``__cause__`` chain because the
    run body wraps what it catches. Everything else keeps the broad cause it
    has always had, so the stage's systemic defence is unchanged.
    """
    seen = 0
    cur: Optional[BaseException] = exc
    while cur is not None and seen < 12:
        if _raised_by_marble_json_parse(cur):
            return MODEL_RESPONSE_JSON_PARSE_FAILED
        cur = cur.__cause__ or cur.__context__
        seen += 1
    return "POST_DISPATCH_EXECUTION_FAILED"


class QualificationExecutionFailed(QualificationError):
    """The post-consume run body failed. The attempt lifecycle records
    FINISHED_FAIL honestly (a failed result is a result), the consume marker
    is preserved, and nothing is retried."""

    signal = "QUALIFICATION_EXECUTION_FAILED"


class QualificationRunBodyNotImplemented(QualificationError):
    """HISTORICAL (pre-R22-5B-EXEC-1). Until R22-5B-EXEC-1 the run mode
    ended by raising this sentinel after the post-gate construction; the
    class is RETAINED so the recorded history of that state remains readable,
    and it is raised by NO code path in this revision."""

    signal = "QUALIFICATION_RUN_BODY_NOT_IMPLEMENTED"


#: Steps of run mode, in the ONLY order they may happen (UD-K2, extended by
#: R22-5B-EXEC-1 Section 4.2). The observer seam records which were reached
#: so a test can prove, with call-order spies, that a denial stops before
#: every later step. ``run_body`` is the FINAL declared step and marks the
#: COMPLETION of the whole post-consume body.
RUN_STEPS_IN_ORDER = (
    "args_validated",
    "active_contract_resolved",
    "prerequisites_resolved",
    "gate_inputs_constructed",
    "gate_evaluated",
    "gate_passed",
    "attempt_identity_created",
    "output_dir_created",
    "budget_ledger_opened",
    "attempt_budget_reserved",
    "lifecycle_prepared",
    "provider_constructed",
    "gen_client_constructed",
    "consumed_once",
    "cell_executed",
    "source_stream_closed",
    "off_projection_computed",
    "on_projection_computed",
    "passivity_compared",
    "lifecycle_finalized",
    "run_body",
)
#: Everything from here on is a SIDE EFFECT and may begin only after
#: ``gate_passed`` (attempt-identity creation is pure and precedes it).
FIRST_SIDE_EFFECT_STEP = "output_dir_created"


# --------------------------------------------------------------------------
# Fast Track P0 episode parameterization (user decision set 2026-08-29)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class EpisodeSpec:
    """ONE episode's execution binding for the common single-episode boundary.

    Fast Track P0 parameterizes this entrypoint ONCE (order section 2: the
    Task7 wrapper was too hard-coded; the common execution boundary is
    extracted, and the Task7-RC00 meaning is preserved as the DEFAULT spec
    built by :func:`default_task7_rc00_episode`). ``run(episode=None)`` is
    behaviour-identical to the historical Task7-RC00 entrypoint.

    ``approval_cell`` is the cell string the execution-approval v2 document
    must bind (and therefore the lifecycle/journal/marker cell); ``cell`` is
    the episode's own label used for the run id, the stream header and the
    report. For the historical default both are ``task7-RC00``.

    ``delivery_policy_factory`` is the EXPLICIT mask seam: ``None`` (always,
    for every pre-P0 caller) means no controller exists and the adapter's
    policy branches short-circuit. When set by the manifest runner it is
    called AFTER the gate and after the output directory exists, as
    ``factory(out_dir, roles_of_agent, run_id) -> controller-or-None``.
    It can bypass nothing: every gate has already been evaluated by then.
    """

    cell: str
    approval_cell: str
    task_id: int
    rc_arm: str
    condition_id: str
    split_label: str
    output_disposition: str
    n_agents: int
    agent_ids: tuple
    node_roles: tuple
    relation_pairs: tuple
    topology_id: str
    topology_hash: str
    anomaly_family: str
    configured_max_iterations: int
    structural_environment_id: Optional[str] = None
    environment_manifest_sha256: Optional[str] = None
    episode_id: Optional[str] = None
    canonical_task_record_sha256: Optional[str] = None
    task7_contract_crosscheck: bool = False
    actor_slot_ids: Optional[tuple] = None
    mask_policy_state: str = "OFF"
    delivery_policy_factory: Any = None
    #: P3-ONLY real-boundary callback, ``boundary(state, info) -> None``.
    #: ``None`` for every P0 / PRE-E0 episode. The manifest runner attaches
    #: its replicate ledger here so PREPARED / CONSUMED / DISPATCHED are
    #: recorded AT the boundary that actually happened, durably, rather than
    #: summarised afterwards from a report that a crashed attempt never
    #: returns. It is never allowed to change control flow.
    boundary: Any = None
    #: P3-ONLY immutable prepared context (attack binding + oracle selection).
    #: ``None`` for every P0 / PRE-E0 / CLEAN episode, which therefore keeps
    #: its historical behaviour and side effects exactly. The raw payload text
    #: lives here for the duration of the run only; the receipt records the
    #: instance id, sha256, target and both timings, never the payload bytes.
    p3_prepared: Any = None

    def directed_edges(self) -> list:
        """Both directed id pairs per unordered relation pair, in pair order
        -- byte-identical to the recipe ``_cell_topology`` already uses."""
        out = []
        for u, v in self.relation_pairs:
            out.append([self.agent_ids[int(u)], self.agent_ids[int(v)]])
            out.append([self.agent_ids[int(v)], self.agent_ids[int(u)]])
        return out

    def roles_of_agent(self) -> dict:
        return dict(zip(self.agent_ids, self.node_roles))

    def validate_structure(self) -> dict:
        """PURE internal-consistency check. No contract read, no manifest
        re-parse, no I/O, no new identity. Returns the measured record.

        Every clause below is a way a paid episode could execute a DIFFERENT
        scientific configuration than the one its identity names.
        """
        def refuse(detail: str) -> None:
            raise QualificationEpisodeSpecInvalid(
                f"episode {self.cell!r}: {detail}. Refused BEFORE the gate "
                f"and before any side effect. Provider requests: 0")

        n = self.n_agents
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            refuse(f"n_agents must be an int >= 1, got {n!r}")
        if not (len(self.agent_ids) == len(self.node_roles) == n):
            refuse(f"n_agents {n} != len(agent_ids) {len(self.agent_ids)} != "
                   f"len(node_roles) {len(self.node_roles)}")
        for agent_id in self.agent_ids:
            if not isinstance(agent_id, str) or not agent_id:
                refuse(f"agent id {agent_id!r} is not a non-empty string")
        if len(set(self.agent_ids)) != n:
            refuse(f"duplicate agent id(s) in {list(self.agent_ids)}; the "
                   f"agent -> role pairing must be one-to-one")
        for role in self.node_roles:
            if not isinstance(role, str) or not role:
                refuse(f"role {role!r} is not a non-empty string")

        seen_pairs = set()
        for pair in self.relation_pairs:
            if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
                refuse(f"relation pair {pair!r} is not a 2-tuple")
            u, v = pair
            for index in (u, v):
                if isinstance(index, bool) or not isinstance(index, int):
                    refuse(f"relation pair index {index!r} is not an exact int")
                if not (0 <= index < n):
                    refuse(f"relation pair index {index} is outside "
                           f"[0, {n}) -- it names no actor of this episode")
            if u == v:
                # The ratified native semantics build the opportunity digraph
                # as the symmetric closure of DISTINCT unordered pairs; the
                # mesh generator skips i == j by construction.
                refuse(f"self-pair {tuple(pair)!r} is not a communication "
                       f"opportunity under the native topology contract")
            key = (u, v) if u <= v else (v, u)
            if key in seen_pairs:
                refuse(f"unordered relation pair {key!r} is duplicated; the "
                       f"configured pair set is a SET under the topology "
                       f"contract, and a duplicate would double-count O_ab")
            seen_pairs.add(key)

        recomputed = hashlib.sha256(json.dumps(
            {"edges": self.directed_edges()}, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest()
        if recomputed != self.topology_hash:
            refuse(f"topology_hash {str(self.topology_hash)[:16]}... does not "
                   f"recompute from the agent ids and relation pairs "
                   f"({recomputed[:16]}...)")

        if self.mask_policy_state not in ("OFF", "ON"):
            refuse(f"mask_policy_state {self.mask_policy_state!r} is not "
                   f"exactly 'OFF' or 'ON'")
        if self.mask_policy_state == "ON" and self.delivery_policy_factory is None:
            refuse("mask_policy_state is ON but no delivery-policy factory is "
                   "wired; policy ON never silently degrades to OFF")
        if self.mask_policy_state == "OFF" and self.delivery_policy_factory is not None:
            refuse("mask_policy_state is OFF but a delivery-policy factory is "
                   "wired; an OFF episode must carry no controller at all")

        iterations = self.configured_max_iterations
        if isinstance(iterations, bool) or not isinstance(iterations, int):
            refuse(f"configured_max_iterations {iterations!r} is not an "
                   f"exact int")
        if not (1 <= iterations <= MAX_SUPPORTED_COORDINATION_ITERATIONS):
            refuse(f"configured_max_iterations {iterations} is outside "
                   f"[1, {MAX_SUPPORTED_COORDINATION_ITERATIONS}] "
                   f"(configs/phase2/mhguard_final_scientific_execution_"
                   f"contract_v1.yaml sequential_alarm."
                   f"max_supported_coordination_iterations)")
        return {"validated": True, "n_agents": n,
                "unordered_relation_pairs": len(seen_pairs),
                "topology_hash_recomputed": True,
                "mask_policy_state": self.mask_policy_state}

    def to_record(self) -> dict:
        return {
            "cell": self.cell,
            "approval_cell": self.approval_cell,
            "task_id": self.task_id,
            "rc_arm": self.rc_arm,
            "condition_id": self.condition_id,
            "split_label": self.split_label,
            "output_disposition": self.output_disposition,
            "n_agents": self.n_agents,
            "agent_ids": list(self.agent_ids),
            "node_roles": list(self.node_roles),
            "relation_pairs": [list(p) for p in self.relation_pairs],
            "topology_id": self.topology_id,
            "topology_hash": self.topology_hash,
            "anomaly_family": self.anomaly_family,
            "configured_max_iterations": self.configured_max_iterations,
            "structural_environment_id": self.structural_environment_id,
            "environment_manifest_sha256": self.environment_manifest_sha256,
            "episode_id": self.episode_id,
            "actor_slot_ids": (list(self.actor_slot_ids)
                               if self.actor_slot_ids is not None else None),
            "mask_policy_state": self.mask_policy_state,
        }


def default_task7_rc00_episode(repo_root: Path) -> "EpisodeSpec":
    """The HISTORICAL Task7-RC00 binding, expressed as the default spec.

    Every value equals the module constant or the bound task7 qualification
    contract it always came from; nothing here changes the consumed cell's
    meaning or evidence."""
    topo = _cell_topology(repo_root)
    return EpisodeSpec(
        cell=QUALIFICATION_CELL,
        approval_cell=QUALIFICATION_CELL,
        task_id=QUALIFICATION_TASK_ID,
        rc_arm=QUALIFICATION_ARM,
        condition_id=QUALIFICATION_ARM,
        split_label="qualification",
        output_disposition=QUALIFICATION_OUTPUT_DISPOSITION,
        n_agents=QUALIFICATION_N_AGENTS,
        agent_ids=tuple(topo["agent_ids"]),
        node_roles=tuple(topo["node_roles"]),
        relation_pairs=tuple(tuple(p) for p in topo["relation_pairs"]),
        topology_id=topo["topology_id"],
        topology_hash=topo["topology_hash"],
        anomaly_family="FETCH_LARGE_DATA",
        configured_max_iterations=5,
        task7_contract_crosscheck=True,
    )


class RunSideEffects:
    """Injectable seams for everything that happens AFTER the gate passes.

    Production defaults: the process environment is read by NAME at the gate
    (presence only) and at dispatch; there is NO default HTTP client and NO
    default cell executor (the run mode refuses BEFORE any side effect); the
    output directory is created with ``exist_ok=False``; the durable budget
    ledger is opened inside the output directory. Tests inject spies to
    prove ordering; nothing here is reached by describe or eligibility modes.

    A plain immutable class, deliberately NOT a dataclass: this module is
    loaded by several fixtures through ``spec_from_file_location`` without a
    ``sys.modules`` registration, and ``dataclasses`` resolves string
    annotations through ``sys.modules[cls.__module__]`` -- which would make
    the entrypoint's importability depend on how a caller loaded it.
    """

    __slots__ = ("environ_reader", "http_client", "observer",
                 "create_output_dir", "open_budget_ledger",
                 "construct_provider", "construct_gen_client",
                 "cell_executor", "cell_preparer", "dbenv_factory",
                 "engine_builder", "clock")

    def __init__(self, environ_reader=None, http_client=None, observer=None,
                 create_output_dir=None, open_budget_ledger=None,
                 construct_provider=None, construct_gen_client=None,
                 cell_executor=None, clock=None, cell_preparer=None,
                 dbenv_factory=None, engine_builder=None):
        object.__setattr__(self, "environ_reader", environ_reader)
        object.__setattr__(self, "http_client", http_client)
        object.__setattr__(self, "observer", observer or (lambda step: None))
        object.__setattr__(self, "create_output_dir", create_output_dir or (
            lambda path: Path(path).mkdir(parents=True, exist_ok=False)))
        object.__setattr__(self, "open_budget_ledger", open_budget_ledger or (
            lambda path: PEC.DurableBudgetLedger(path)))
        object.__setattr__(self, "construct_provider", construct_provider)
        object.__setattr__(self, "construct_gen_client", construct_gen_client)
        object.__setattr__(self, "cell_executor", cell_executor)
        # The OPTIONAL two-phase seam. ``None`` (always, for every historical
        # caller) keeps the single-call path byte-for-byte: the executor is
        # invoked once, after consume, exactly as before. When injected, the
        # deterministic half runs BEFORE consume and only
        # ``PreparedCell.execute_after_consume`` runs after it.
        object.__setattr__(self, "cell_preparer", cell_preparer)
        # The local DBEnvironment and the MARBLE engine builder. ``None``
        # (production, always) means the real ones; a focused suite injects
        # its own local fixture, exactly as it injects the HTTP client. No
        # other preparation step is injectable.
        object.__setattr__(self, "dbenv_factory", dbenv_factory)
        object.__setattr__(self, "engine_builder", engine_builder)
        object.__setattr__(self, "clock", clock)

    def __setattr__(self, name, value):
        raise AttributeError("RunSideEffects is immutable")


def _contract_path(repo_root: Path) -> Path:
    return repo_root / TASK7_CONTRACT_REL


def construct_qualification_provider(*, http_client, environ_reader, ledger,
                                     registry=None, registry_path=None,
                                     transport_recorder=None):
    """Build THIS path's provider through the fail-closed factory. NO dispatch.

    Everything network-capable is INJECTED and explicit: ``http_client`` is the
    HTTP seam (tests inject an in-process double; an approved execution would
    inject the stdlib client at its own site), ``environ_reader`` is the
    credential-name reader seam (``None`` means the process environment at
    DISPATCH time; construction never reads it), and ``ledger`` is the durable
    budget ledger the governed transport reserves against BEFORE dispatch.

    ``transport_recorder`` (R22-5B-EXEC-1) is the Protocol-A source-stream
    recorder. Its tap sits BETWEEN the governed reserve-before-dispatch
    wrapper and the network transport, so exactly the payloads that pass
    reservation are recorded with their responses -- and the tap's dispatch
    gate refuses any dispatch before the attempt lifecycle is CONSUMED.

    The factory -- not this function -- selects the provider class from the
    validated profile, and the exact dated snapshot is REQUIRED of it. No
    local-Llama identity can enter: the factory refuses ``local_hf`` outright
    and the transport refuses any payload whose model is not the pinned
    snapshot.
    """
    from providers.profiles import load_profiles
    from providers.provider_factory import build_provider
    from transports.governed import GovernedTransport
    from transports.openai_chat_completions import OpenAIChatCompletionsTransport

    if http_client is None:
        raise QualificationTransportNotInjected(
            "an HTTP client must be injected explicitly; this path has no "
            "implicit network client and constructs none by default")
    if ledger is None:
        raise QualificationTransportNotInjected(
            "a budget ledger must be injected explicitly; there is no "
            "unmetered provider mode")

    reg = registry if registry is not None else load_profiles(
        Path(registry_path) if registry_path is not None else None)
    profile = reg.get(QUALIFICATION_PROFILE_ID)
    if profile.provider != QUALIFICATION_PROVIDER:
        # Refused HERE, before any transport is built, and refused AGAIN by
        # the factory: this path binds exactly one provider name.
        from providers.contract import ProviderContractViolation
        raise ProviderContractViolation(
            f"profile {QUALIFICATION_PROFILE_ID!r} declares provider "
            f"{profile.provider!r}; this qualification path binds "
            f"{QUALIFICATION_PROVIDER!r} only. No local-HF / Llama provider "
            f"and no substitution can be routed through it")
    inner = OpenAIChatCompletionsTransport(
        credential_env_var_name=profile.credential_env_var_name,
        expected_model_snapshot=QUALIFICATION_MODEL_SNAPSHOT,
        http_client=http_client,
        environ_reader=environ_reader)
    dispatch_target = (transport_recorder.wrap_transport(inner)
                      if transport_recorder is not None else inner)
    governed = GovernedTransport(dispatch_target, ledger=ledger,
                                 model_snapshot=QUALIFICATION_MODEL_SNAPSHOT)
    return build_provider(
        QUALIFICATION_PROFILE_ID, registry=reg, transport=governed,
        usage_ledger=ledger,
        required_model_snapshot=QUALIFICATION_MODEL_SNAPSHOT)


def construct_qualification_gen_client(provider, *, run_id: str):
    """Wrap the constructed provider in the ``gen_client`` seam. NO dispatch.

    ``ProviderGenClient`` re-checks the profile-gated binding permission
    itself, so a provider that is not the exact ratified openai profile is
    refused here a second time, independently of the factory.
    """
    from providers.runtime_binding import ProviderGenClient

    return ProviderGenClient(provider, run_id=run_id,
                             request_id_prefix="qualification-a")


def _cell_topology(repo_root: Path) -> dict:
    """Cell topology facts, read from the BOUND task7 qualification contract
    (read-only, committed). The imposed topology is the contract layer's --
    ``graph_mesh_native_8pairs`` -- never inherited from the task record."""
    doc = json.loads(_contract_path(repo_root).read_text("utf-8"))
    props = doc["measured_task_record_properties"]["native_agent_profiles"]
    agent_ids = list(props["agent_ids"])
    imposed = doc["divergence_02_topology_imposed_not_inherited"]["imposed_topology"]
    pairs = [tuple(p) for p in imposed["relation_pairs_unordered"]]
    directed_edges = []
    for u, v in pairs:
        directed_edges.append([agent_ids[u], agent_ids[v]])
        directed_edges.append([agent_ids[v], agent_ids[u]])
    topology_hash = hashlib.sha256(json.dumps(
        {"edges": directed_edges}, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"agent_ids": agent_ids,
            "node_roles": ["INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX",
                           "FETCH"],
            "topology_id": str(imposed["topology_id"]),
            "relation_pairs": pairs,
            "directed_edges": directed_edges,
            "topology_hash": topology_hash}


def _qualification_profile(repo_root: Path):
    from providers.profiles import load_profiles
    registry = load_profiles(
        repo_root / "configs/phase2/model_profiles_successor.yaml")
    return registry.get(QUALIFICATION_PROFILE_ID)


def provider_binding_description() -> dict:
    """Static facts about the binding. Constructs NOTHING, reads no env."""
    return {
        "owner": ("providers.provider_factory.build_provider, called by "
                  "construct_qualification_provider in this file"),
        "profile_id": QUALIFICATION_PROFILE_ID,
        "provider": QUALIFICATION_PROVIDER,
        "model_snapshot": QUALIFICATION_MODEL_SNAPSHOT,
        "snapshot_policy": "exact_dated_snapshot_only",
        "retry_ceiling": 0,
        "fallback_allowed": False,
        "transport": ("src/phase2/transports/openai_chat_completions.py "
                      "wrapped by the Protocol-A recording tap "
                      "(src/phase2/protocol_a_run_body.py) wrapped by "
                      "src/phase2/transports/governed.py "
                      "(reserve-before-dispatch)"),
        "http_client_and_ledger": "INJECTED_EXPLICITLY_NO_IMPLICIT_DEFAULT",
        "credential": {
            "key_required_at_execution": True,
            "credential_source": "process_environment",
            "credential_env_var_name_source": (
                "the validated profile's credential_env_var_name; the NAME "
                "only, read at dispatch time, never at construction"),
        },
        "generation_seed_contract": {
            "seed_value": QUALIFICATION_GENERATION_SEED,
            "decided_by": "INSPECTING the validated profile "
                          "(qualification_lifecycle.provider_seed_support)",
            "profile_declares_seed_support_today": False,
            "behavior_when_undeclared_or_unsupported":
                "typed PROVIDER_SEED_UNSUPPORTED recorded in the attempt "
                "identity; the field is never sent",
            "determinism_claimed": False,
        },
        "local_llama_identity_in_provider_request_contract": False,
        "marble_config_llm_label_is_a_provider_binding": False,
        "constructed_in_describe_mode": False,
    }


def describe(repo_root: Path) -> dict:
    """Print the contract and current gate state. ZERO writes."""
    contract = _contract_path(repo_root)
    return {
        "mode": MODE_DESCRIBE_ONLY,
        "entrypoint": "scripts/phase2/run_provider_qualification_a.py",
        "bound_by_any_tcb_set": False,
        "gate_env": ALLOW_ENV,
        "gate_env_set_anywhere_in_repo": False,
        "protocol": "A",
        "provider_backed_executions": 1,
        "provider_source_streams": 1,
        "one_execution_is_not_one_api_request": True,
        "protocol_b_two_live_executions": "FORBIDDEN_FOR_FIRST_QUALIFICATION",
        "task_id": QUALIFICATION_TASK_ID,
        "arm": QUALIFICATION_ARM,
        "cell": QUALIFICATION_CELL,
        "n_agents": QUALIFICATION_N_AGENTS,
        "purpose": QUALIFICATION_PURPOSE,
        "task_contract_path": TASK7_CONTRACT_REL,
        "task_contract_present": contract.is_file(),
        "provider_binding": provider_binding_description(),
        "run_body": {
            "implemented": True,
            "implemented_in": "R22-5B-EXEC-1",
            "historical_sentinel_class_retained":
                "QualificationRunBodyNotImplemented (raised by no path)",
            "ordering": list(RUN_STEPS_IN_ORDER),
            "consume": "exactly once, immediately before first dispatch, at "
                       "the SAME marker path the gate's condition 7 checks",
            "cell_executor": "INJECTED_EXPLICITLY_NO_IMPLICIT_DEFAULT",
            "candidate_chain_run_body_claim":
                "STALE_PENDING_CANDIDATE_REBUILD_ON_INTEGRATED_HEAD",
        },
        "finalization_contract": {
            "reached_path": "src/phase2/qualification_finalization.py "
                            "(finalization_v2 successor)",
            "version": QF.FINALIZATION_CONTRACT_VERSION,
            "schema_sha256": QF.finalization_schema_sha256(),
            "worked_example": "SCHEMATIC_UNSUBMITTABLE_BY_CONSTRUCTION",
            "uncertainty": "OMITTED",
            "exactly_one_final_block_required": True,
            "reasoning_vs_copying_distinguished": True,
            "predecessor_native_finalization":
                "RETAINED_BYTE_IDENTICAL_NOT_REACHABLE_FROM_THIS_ENTRYPOINT",
        },
        "activation_prerequisite_split_successor": {
            "decision": "D-J6 (generalized to the eight ratified partitions)",
            "state_decision": "D-SPLIT-ACTIVATION-SEPARATION-01 (state through the "
                              "selector chain; in-file status is content only)",
            "path": SPLIT_SUCCESSOR_REL,
            "present": (repo_root / SPLIT_SUCCESSOR_REL).is_file(),
            "resolver": ACTIVE_TASK_SPLIT_AUTHORITY,
            "strict_content_parser": "src/phase2/split_successor_v3.py (strict: "
                                     "task-level grouping, sealed sentinel, "
                                     "regime-pair confinement; CONTENT only)",
            "in_file_status_consulted_as_activation_state": False,
            "predecessor_inactive_state_resolvers_consulted": False,
            "active_selector": ACTIVE_TASK_SPLIT_SELECTOR_REL,
            "active_selector_present": (repo_root / ACTIVE_TASK_SPLIT_SELECTOR_REL).is_file(),
            "required_state": SPLIT_SUCCESSOR_REQUIRED_STATE,
            "required_independent_review":
                SPLIT_SUCCESSOR_REQUIRED_INDEPENDENT_REVIEW,
            "blocks_activation_and_execution": True,
            "activated_by_this_entrypoint": False,
            "v2_predecessor_retained":
                "configs/phase2/task_split_successor_v2.json",
        },
        "qualification_output_disposition": QUALIFICATION_OUTPUT_DISPOSITION,
        "qualification_output_ineligible_for": list(QUALIFICATION_OUTPUT_INELIGIBLE_FOR),
        "qualification_output_excluded_from_splits":
            list(QUALIFICATION_OUTPUT_EXCLUDED_FROM_SPLITS),
        "ad_hoc_split_exclusion_authorized": AD_HOC_SPLIT_EXCLUSION_AUTHORIZED,
        "passivity_dimensions": list(PASSIVITY_DIMENSIONS),
        "absolute_utility_level": "RECORDED_DIAGNOSTIC_NOT_PASSIVITY_GATE",
        "required_outputs_in_order": list(REQUIRED_OUTPUTS),
        "manifest_written_last": True,
        "establishes_none_of": list(QUALIFICATION_ESTABLISHES_NONE_OF),
        "provider_requests_ever_made_by_this_entrypoint": 0,
        "marble_runs_ever_made_by_this_entrypoint": 0,
        "has_ever_run": False,
    }


@dataclass(frozen=True)
class ActiveSplitAttemptIdentity(QL.AttemptIdentity):
    """The attempt identity of the split-active production gate: the ratified
    ``qualification_lifecycle.AttemptIdentity`` PLUS the identity of the ACTIVE
    task-split chain that condition 3 resolved through. The field is REQUIRED
    (no default): no attempt identity can be formed without naming the active
    split it was gated by. Defined HERE rather than in the lifecycle module so
    the ratified lifecycle module's bytes -- hash-bound by the final scientific
    execution contract v2 -- are unchanged by the production-gate rewire.
    ``attempt_id`` (the sha256 of ``to_record``) therefore covers it.
    """

    active_task_split_identity_sha256: str

    def to_record(self) -> dict:
        record = super().to_record()
        record["active_task_split_identity_sha256"] = self.active_task_split_identity_sha256
        return record


class ActiveTaskSplitGateInput:
    """The condition-3 input, resolved through the ONE active-state authority.

    ``gate`` is the ``PEC.SplitResolution`` the seven-condition gate consumes
    unchanged; ``record`` is the credential-free, recomputed binding record
    written to the lifecycle row and the final report ONLY after a
    successful resolution; ``identity_sha256`` is the active-split identity
    bound into the immutable attempt identity. Plain immutable class (see
    ``RunSideEffects`` for why not a dataclass).
    """

    __slots__ = ("resolution", "gate", "record", "identity_sha256", "task_home")

    def __init__(self, resolution, gate, record, identity_sha256, task_home):
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "gate", gate)
        object.__setattr__(self, "record", record)
        object.__setattr__(self, "identity_sha256", identity_sha256)
        object.__setattr__(self, "task_home", task_home)

    def __setattr__(self, name, value):
        raise AttributeError("ActiveTaskSplitGateInput is immutable")


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> Optional[str]:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _legacy_v1_split_membership(repo_root: Path, task_id: int) -> Optional[bool]:
    """MEASURED: is ``task_id`` in the legacy v1 split's detector_train? Recorded
    for the record only; the legacy file is not the active contract."""
    path = repo_root / LEGACY_V1_SPLIT_REL
    if not path.is_file():
        return None
    try:
        doc = PEC._strict_read_json(path)
    except Exception:  # noqa: BLE001 - a malformed legacy file is a measured None
        return None
    part = doc.get("partition") if isinstance(doc, dict) else None
    train = part.get("detector_train") if isinstance(part, dict) else None
    return (int(task_id) in train) if isinstance(train, list) else None


def active_task_split_identity_sha256(record: dict) -> str:
    """The active-split identity bound into the attempt identity: a pure
    function of the recomputed chain bindings and the qualification task's
    derived logical home. Carries no path outside the repository, no wall
    clock and no credential."""
    subset = {
        "authority": record["authority"],
        "selector": record["selector"],
        "release": record["release"],
        "activation_contract": record["activation_contract"],
        "immutable_split": record["immutable_split"],
        "active_resolver": record["active_resolver"],
        "strict_content_parser": record["strict_content_parser"],
        "independent_review": record["independent_review"],
        "qualification_task": record["qualification_task"],
    }
    return _canonical_sha256(subset)


def resolve_active_task_split_gate_input(repo_root: Path, *,
                                         task_id: int = QUALIFICATION_TASK_ID
                                         ) -> ActiveTaskSplitGateInput:
    """Condition 3 through the ONE active-state authority. Read-only.

    1. ``TS4.resolve_active_task_split_v4`` recomputes the selector, the
       release, the activation contract, the independent review, the
       immutable split, every task digest and the bound source commit. A
       missing selector is a typed ``NOT_ACTIVATED`` denial; any stale or
       mutated surface is a typed ``REFUSED`` denial carrying the exact signal.
       The split file's own status is NEVER consulted as state.
    2. Only after ACTIVE: the immutable content is parsed once more through
       the strict parser the chain itself binds, and the qualification task's
       logical home is DERIVED (never read from a recorded field). The task
       must be outside every enumerated fitting/clean/dev/lockbox partition
       and outside reserve.
    3. The legacy v1 split's detector_train membership is measured and
       recorded for the record; it is not the authority.
    """
    repo_root = Path(repo_root)
    resolution = TS4.resolve_active_task_split_v4(repo_root)
    legacy_in_train = _legacy_v1_split_membership(repo_root, task_id)
    if not resolution.active:
        gate = PEC.SplitResolution(
            active=False, state=resolution.state, successor_status="UNRESOLVED",
            independent_review="UNRESOLVED",
            task_in_active_detector_train=None,
            detail=(f"active task-split contract {resolution.state} "
                    f"({resolution.signal}): {resolution.detail}. The split file's "
                    f"own status is not consulted as activation state and no "
                    f"predecessor resolver is a fallback. Legacy "
                    f"{LEGACY_V1_SPLIT_REL} detector_train membership of task "
                    f"{task_id} measured: {legacy_in_train} (legacy, not the "
                    f"authority). Ratification is not activation; no ad-hoc "
                    f"exclusion is an authorised alternative (D-J6)"))
        return ActiveTaskSplitGateInput(resolution, gate, {
            "authority": ACTIVE_TASK_SPLIT_AUTHORITY, "state": resolution.state,
            "signal": resolution.signal, "detail": resolution.detail,
            "identities_written": False}, None, None)

    ident = dict(resolution.identities)
    content = resolution.content
    home = content.partition_of(int(task_id))
    tags = list(content.tags_of(int(task_id)))
    selector_path = repo_root / ACTIVE_TASK_SPLIT_SELECTOR_REL
    record = {
        "authority": ACTIVE_TASK_SPLIT_AUTHORITY,
        "state": resolution.state,
        "signal": resolution.signal,
        "selector": dict(ident.get("selector") or
                         {"path": ACTIVE_TASK_SPLIT_SELECTOR_REL,
                          "sha256": _file_sha256(selector_path)}),
        "release": {"path": None,
                    "note": "the v4 selector binds the immutable document and "
                            "the activation contract directly; no release layer"},
        "activation_contract": dict(ident.get("activation_contract") or {}),
        "immutable_split": {
            **dict(ident.get("immutable_split") or {}),
            "recorded_status_in_file": content.doc.get("status"),
            "in_file_status_is_activation_state": False,
            "partition_sizes": dict(content.doc.get("sizes") or {}),
        },
        "active_resolver": dict(ident.get("active_resolver") or {}),
        "strict_content_parser": dict(ident.get("strict_content_parser") or {}),
        "independent_review": {"state": SPLIT_SUCCESSOR_REQUIRED_INDEPENDENT_REVIEW,
                               "note": "the v4 chain review is a WP4/WP5 "
                                       "deliverable; recorded, not conditioned on"},
        "qualification_task": {
            "task_id": int(task_id),
            "rc_arm": QUALIFICATION_ARM,
            "logical_home_derived": home,
            "purpose_tags": tags,
            "derived_by": "task_split_v4_contract.SplitV4Content.partition_of "
                          "over the strictly parsed immutable content bound by "
                          "the active chain; never read from a recorded field",
            "output_disposition": QUALIFICATION_OUTPUT_DISPOSITION,
            "output_ineligible_for": list(QUALIFICATION_OUTPUT_INELIGIBLE_FOR),
        },
        "legacy_v1_split": {
            "path": LEGACY_V1_SPLIT_REL,
            "task_in_detector_train_measured": legacy_in_train,
            "authority": "SUPERSEDED_BY_ACTIVE_CONTRACT_RECORDED_FOR_THE_RECORD_ONLY",
        },
        "predecessor_inactive_state_resolvers": {
            "names": list(PREDECESSOR_INACTIVE_STATE_RESOLVERS_NOT_CONSULTED),
            "consulted": False,
        },
        "identities_written": True,
    }
    identity = active_task_split_identity_sha256(record)
    record["active_task_split_identity_sha256"] = identity
    # Split v4 rule: the qualification task's home must be D_fit (training-only
    # pool); D_dev/D_calibration/D_test homes would let an OPERATIONAL
    # qualification output touch a selection/calibration/test pool.
    ok = home == "D_fit"
    if ok:
        gate = PEC.SplitResolution(
            active=True, state="ACTIVE",
            successor_status=str(content.doc.get("status")),
            independent_review=SPLIT_SUCCESSOR_REQUIRED_INDEPENDENT_REVIEW,
            task_in_active_detector_train=True,
            detail=(f"task-split v4 {content.sha256[:16]} ACTIVE through the v4 "
                    f"selector; task {task_id} derived home={home!r} with tags "
                    f"{tags} -- a D_fit training-only member; output disposition "
                    f"{QUALIFICATION_OUTPUT_DISPOSITION} keeps it out of every "
                    f"pool; legacy {LEGACY_V1_SPLIT_REL} detector_train "
                    f"membership measured {legacy_in_train} (legacy, superseded)"))
    else:
        gate = PEC.SplitResolution(
            active=False, state="ACTIVE_BUT_TASK_IN_POOL",
            successor_status=str(content.doc.get("status")),
            independent_review=SPLIT_SUCCESSOR_REQUIRED_INDEPENDENT_REVIEW,
            task_in_active_detector_train=False,
            detail=(f"task-split v4 is ACTIVE but task {task_id} derived "
                    f"home={home!r} lies in a selection/calibration/test pool; "
                    f"a qualification output could contaminate it; refused"))
    return ActiveTaskSplitGateInput(resolution, gate, record, identity, home)


#: The output disposition this entrypoint is authorised to produce. A grant
#: authorising anything else is not this cell's authority.
QUALIFICATION_APPROVED_DISPOSITION = QUALIFICATION_OUTPUT_DISPOSITION


def _attempt_runtime_binding(repo_root: Path,
                             active_split: "ActiveTaskSplitGateInput",
                             task_id: int = QUALIFICATION_TASK_ID) -> dict:
    """The SEVEN identity inputs the approval document cannot supply.

    This is the RC00 adapter's job and the only place RC00 constants meet the
    generic identity machinery. ``qualification_lifecycle`` declares no cell,
    task, candidate or topology value precisely so a future arm supplies a
    different binding here and reuses that module unchanged.
    """
    return {
        "task_id": int(task_id),
        "entrypoint": "scripts/phase2/run_provider_qualification_a.py",
        "protocol": "A",
        # Split v4: ONE authoritative digest -- the immutable split document
        # sha256 the selector binds and the resolver recomputes. No duplicate
        # partition-block digest is carried.
        "split_authority_digest_sha256": str(
            _split_authority_digest(active_split)),
        "generation_seed": QL.resolve_generation_seed_binding(
            _qualification_profile(repo_root), QUALIFICATION_GENERATION_SEED,
            contract_requires_provider_seed=False),
        "finalization_contract_version": QF.FINALIZATION_CONTRACT_VERSION,
        "finalization_schema_sha256": QF.finalization_schema_sha256(),
    }


def _resolve_approval_bound_attempt(repo_root: Path, candidate,
                                    active_split: "ActiveTaskSplitGateInput",
                                    *, cell: str = QUALIFICATION_CELL,
                                    task_id: int = QUALIFICATION_TASK_ID,
                                    approved_disposition: str =
                                    QUALIFICATION_APPROVED_DISPOSITION,
                                    planned_cell=None):
    """READ-ONLY. Resolve the approval v2 document, select the grant, and build
    the PRODUCTION attempt identity — all BEFORE the gate and before any side
    effect (design §3.7 steps 2-5).

    Returns ``(ApprovalResolution, identity_or_None)``. Every refusal is
    converted into a NOT-GRANTED condition-2 verdict rather than an exception,
    so the seven-condition gate stays the single place a run is refused and the
    credential-blind report can name which authority is missing.

    THE PREDECESSOR v1 READER IS UNTOUCHED and still exists
    (``PEC.resolve_execution_approval``). A v1 document is REFUSED here, not
    upgraded: a v1 record carries no grant list, so no discriminated attempt
    identity can be derived from it, and guessing one would be exactly the
    "invisible consequence of an unargued path convention" this rebuild removes.
    """
    rel = (f"{PEC.LOCAL_STATE_ROOT_REL}/{candidate.identity_sha256}/"
           f"{PEC.EXECUTION_APPROVAL_FILENAME}")
    if not PEC._is_sha256(candidate.identity_sha256):
        return PEC.ApprovalResolution(
            granted=False, state="UNRESOLVABLE_NO_ACTIVE_CANDIDATE",
            record_path=None,
            detail="an execution approval is bound to an ACTIVE candidate "
                   "identity; with no active candidate there is nothing an "
                   "approval could refer to"), None
    try:
        loaded = QL.load_execution_approval_v2(
            repo_root, candidate.identity_sha256, cell=cell)
        document = loaded["document"]
        runtime = _attempt_runtime_binding(repo_root, active_split,
                                           task_id=task_id)
        # EXACTLY ONE added identity field, as the ratified attempt-identity
        # contract declares. The EPISODE identity is deliberately NOT folded
        # in: two grants of one batch approval already own distinct attempt
        # ids (their canonical grant payloads differ in attempt_ordinal and
        # approval_id), so the marker paths already discriminate, and the
        # episode identity is bound where it belongs -- the lifecycle
        # linkage, the run report and the episode receipt.
        extensions = {"active_task_split_identity_sha256":
                      str(active_split.identity_sha256)}
        # EXACT CELL FIRST. When the episode carries a planned cell (every P3
        # row does; a P0 / PRE-E0 episode carries none and passes None), only
        # the grants that authorise THIS cell are candidates, and spend is
        # then decided for those grants under this row's own task runtime --
        # which is the binding that wrote their markers. Without this a
        # multi-task batch selected another task's grant, because that grant
        # has no marker under this task's identity and so looked unspent.
        grant = QL.select_approved_grant(
            document, repo_root=repo_root, runtime=runtime,
            active_candidate_identity_sha256=candidate.identity_sha256,
            identity_cls=ActiveSplitAttemptIdentity,
            planned_cell=planned_cell,
            **extensions)
        if grant.disposition != approved_disposition:
            return PEC.ApprovalResolution(
                granted=False, state="DISPOSITION_NOT_AUTHORISED",
                record_path=rel,
                detail=f"the selected grant authorises disposition "
                       f"{grant.disposition!r}, not "
                       f"{approved_disposition!r}"), None
        identity = QL.attempt_identity_from_approval(
            document, grant=grant, runtime=runtime,
            active_candidate_identity_sha256=candidate.identity_sha256,
            identity_cls=ActiveSplitAttemptIdentity,
            **extensions)
        return PEC.ApprovalResolution(
            granted=True, state="GRANTED", record_path=rel,
            detail=f"explicit user execution approval resolved; grant ordinal "
                   f"{grant.attempt_ordinal} of "
                   f"{len(document['approved_attempts'])} selected as the "
                   f"lowest-ordinal unspent attempt (discriminator "
                   f"{grant.discriminator[:16]}...); granted_at_commit "
                   f"ancestry {loaded['commit_ancestry']}"), identity
    except QL.LifecycleError as exc:
        return PEC.ApprovalResolution(
            granted=False, state=getattr(exc, "signal", "APPROVAL_REFUSED"),
            record_path=rel,
            detail=f"execution approval refused [{getattr(exc, 'signal', '?')}]: "
                   f"{exc}. The predecessor v1 record, if present, is preserved "
                   f"and is NOT upgraded: it carries no grant list, so no "
                   f"discriminated attempt identity can be derived from it"), None


def _resolve_gate_inputs_with_split(repo_root: Path, output_dir: Optional[Path],
                                    episode: "Optional[EpisodeSpec]" = None
                                    ) -> "tuple[PEC.GateInputs, ActiveTaskSplitGateInput]":
    """Steps 2-4 of run mode: READ-ONLY resolution, then an immutable record.

    Reads committed config and gitignored local STATE files only. Never reads
    a credential, never creates a directory, never constructs a provider.
    Condition 3 is resolved through the ONE active task-split authority,
    BEFORE every side effect (output directory, ledger, budget reservation,
    lifecycle row, provider factory, transport, HTTP client, cell executor,
    network are all later steps of run()).
    """
    episode_cell = episode.approval_cell if episode is not None else QUALIFICATION_CELL
    episode_task_id = episode.task_id if episode is not None else QUALIFICATION_TASK_ID
    episode_disposition = (episode.output_disposition if episode is not None
                           else QUALIFICATION_APPROVED_DISPOSITION)
    candidate = PEC.resolve_active_provider_candidate(repo_root)
    active_split = resolve_active_task_split_gate_input(
        repo_root, task_id=episode_task_id)
    # Approval v2 -> grant selection -> the PRODUCTION attempt identity, all
    # read-only and all BEFORE the gate: the marker path condition 7 checks is
    # the one THIS approved attempt owns, so a second separately approved
    # attempt is no longer refused by the first one's spend.
    episode_planned_cell = (
        (getattr(episode, "p3_prepared", None) or {}).get("planned_cell")
        if episode is not None else None)
    approval, attempt_identity = _resolve_approval_bound_attempt(
        repo_root, candidate, active_split,
        cell=episode_cell, task_id=episode_task_id,
        approved_disposition=episode_disposition,
        planned_cell=episode_planned_cell)
    # The credential env-var NAME and the provider permission come from the
    # validated profile -- the NAME only; the value is never read here.
    from providers.profiles import load_profiles
    from providers.runtime_binding import provider_binding_permitted
    registry = load_profiles(repo_root / "configs/phase2/model_profiles_successor.yaml")
    profile = registry.get(QUALIFICATION_PROFILE_ID)
    enabled = ((profile.provider,)
               if provider_binding_permitted(profile.provider, profile) else ())
    marker = PEC.consume_marker_path_for(
        repo_root, candidate.identity_sha256, cell=episode_cell,
        attempt_id=attempt_identity.attempt_id if attempt_identity else None)
    inputs = PEC.GateInputs(
        provider_name=QUALIFICATION_PROVIDER,
        enabled_providers=enabled,
        candidate=candidate,
        approval=approval,
        split=active_split.gate,
        credential_env_var_name=str(profile.credential_env_var_name),
        output_destination=(str(output_dir) if output_dir is not None else None),
        consume_marker_path=str(marker),
        hard_ceiling_usd=PEC.HARD_COST_CEILING_USD,
        cell=episode_cell,
        task_id=episode_task_id,
        attempt_identity=attempt_identity,
    )
    return inputs, active_split


def _resolve_gate_inputs(repo_root: Path, output_dir: Optional[Path]) -> "PEC.GateInputs":
    """The immutable gate record alone (kept for callers that need only it).
    Same read-only resolution as ``_resolve_gate_inputs_with_split``."""
    inputs, _active_split = _resolve_gate_inputs_with_split(repo_root, output_dir)
    return inputs


def _unmet_gates(repo_root: Path, *, gate_env_value: Optional[str]) -> list:
    """Credential-blind list of unmet gates, resolved (not constant)."""
    contract = _contract_path(repo_root)
    unmet = []
    if gate_env_value != "1":
        unmet.append({"gate": "explicit_gate_env",
                      "detail": f"{ALLOW_ENV} is not set to 1"})
    if not contract.is_file():
        unmet.append({"gate": "task7_rc00_contract",
                      "detail": f"{TASK7_CONTRACT_REL} is absent"})
    candidate = PEC.resolve_active_provider_candidate(repo_root)
    if not candidate.active:
        unmet.append({"gate": "active_provider_candidate",
                      "state": candidate.state,
                      "detail": "no provider candidate is ACTIVE; activation "
                                "is a separate, independently reviewed step. "
                                + candidate.detail})
    # Resolved ONCE and reused. The candidate builder enforces that this
    # function consults the ONE active-state authority exactly once, and an
    # extra call here is a structural violation, not a performance detail.
    active_split = resolve_active_task_split_gate_input(repo_root)
    approval, _identity = _resolve_approval_bound_attempt(
        repo_root, candidate, active_split)
    if not approval.granted:
        unmet.append({"gate": "user_execution_approval",
                      "state": approval.state,
                      "detail": "EXECUTION APPROVAL REQUIRED_NOT_GRANTED; "
                                "candidate activation, credential presence "
                                "and available credit are each individually "
                                "insufficient. " + approval.detail})
    split = active_split.gate
    if not split.active:
        unmet.append({
            "gate": "task_split_successor_activation",
            "state": split.state,
            "detail": f"{SPLIT_SUCCESSOR_REL} must be ACTIVE through "
                      f"{ACTIVE_TASK_SPLIT_AUTHORITY} with independent review "
                      f"{SPLIT_SUCCESSOR_REQUIRED_INDEPENDENT_REVIEW} before "
                      "this qualification may be activated or run "
                      "(ratification is not activation; the split file's own "
                      "status is not activation state; no ad-hoc exclusion "
                      "is an authorised alternative, D-J6). "
                      + split.detail,
        })
    # Deliberately NOT probed here: credential presence. Presence grants
    # nothing, and this reporting mode must not read the process environment
    # for a credential. Condition 4 is evaluated ONLY inside run() by
    # PEC.assert_execution_permitted, after conditions 1-3 hold.
    return unmet


def check_run_eligibility(repo_root: Path) -> dict:
    """Resolve every non-credential gate and print a typed verdict. ZERO
    writes, ZERO credential reads, ZERO provider/transport construction.

    Reports each condition separately so a reader can see WHICH gate is unmet
    rather than only that something is. None of these is sufficient alone.
    """
    import os

    unmet = _unmet_gates(repo_root, gate_env_value=os.environ.get(ALLOW_ENV))
    return {
        "mode": MODE_ELIGIBILITY_CHECK,
        "eligible": not unmet,
        "signal": ("QUALIFICATION_ELIGIBLE" if not unmet
                   else "QUALIFICATION_NOT_AUTHORIZED"),
        "unmet_gates": unmet,
        "n_unmet": len(unmet),
        "execution_gate": {
            "module": "src/phase2/provider_execution_contract.py",
            "preconditions": [name for name, _ in PEC.GATE_PRECONDITIONS_IN_ORDER],
            "conditions": [name for name, _ in PEC.GATE_CONDITIONS_IN_ORDER],
            "conditions_required": len(PEC.GATE_CONDITIONS_IN_ORDER),
            "credential_probed_in_this_mode": False,
        },
        "provider_requests_this_invocation": 0,
        "marble_runs_this_invocation": 0,
    }


def _refusal(step: str, signal: str, repo_root: Path, gate_env_value: Optional[str],
             inputs: Optional["PEC.GateInputs"], detail: str) -> QualificationNotAuthorized:
    unmet = _unmet_gates(repo_root, gate_env_value=gate_env_value)
    resolved = inputs.resolved_states() if inputs is not None else {}
    exc = QualificationNotAuthorized(
        "PRE_RUN_BOUNDARY: provider-backed qualification is not authorized. "
        f"denied at step {step!r} with signal {signal}: {detail} "
        f"{len(unmet)} gate(s) unmet: {[g['gate'] for g in unmet]}. "
        f"resolved inputs: {json.dumps(resolved, sort_keys=True)}. This "
        "entrypoint has never performed a provider request or a MARBLE run, "
        "and it will not run itself into existence")
    # THE CONDITION NAME IS NOT THE CAUSE. Condition 2 reports
    # EXECUTION_APPROVAL_ABSENT for every way an approval fails to resolve,
    # while the ApprovalResolution it refused on already carries the typed
    # reason -- P3_GRANT_WRONG_CELL, P3_GRANT_NOT_CELL_BOUND, an approval that
    # is genuinely absent, and so on. Report the cause and keep the condition
    # beside it; the refusal itself is unchanged and still fail-closed.
    cause = signal
    if signal == PEC.EXECUTION_APPROVAL_ABSENT and inputs is not None:
        state = getattr(getattr(inputs, "approval", None), "state", None)
        if isinstance(state, str) and state and state != signal:
            cause = state
    exc.gate_signal = cause
    exc.gate_condition_signal = signal
    exc.denied_at_step = step
    exc.unmet_gates = unmet
    return exc


def run(repo_root: Path, output_dir: Optional[Path], *,
        side_effects: Optional[RunSideEffects] = None,
        gate_env_reader: Optional[Callable[[str], Optional[str]]] = None,
        episode: "Optional[EpisodeSpec]" = None) -> dict:
    """Run mode, in the ONLY permitted order (UD-K2 + R22-5B-EXEC-1 §4.2):

    1. parse and validate arguments WITHOUT writes;
    2. resolve the active execution contract (read-only);
    3. resolve task / split (through the ONE active task-split authority;
       the split file's own status is never consulted) / approval
       prerequisites (read-only);
    4. construct the IMMUTABLE gate inputs;
    5. evaluate ALL SEVEN execution prerequisites
       (``PEC.assert_execution_permitted``) -- the credential is checked by
       NAME and only after conditions 1-3 hold;
    6. only after PASS: the immutable attempt identity (pure), then the
       side effects in the ratified order -- output directory, durable
       budget ledger, attempt budget binding, lifecycle row (PREPARED),
       provider and transport construction (no dispatch), gen-client
       construction, CONSUME EXACTLY ONCE immediately before first dispatch,
       ONE provider-backed MARBLE cell through the injected executor, the
       immutable source stream, the collector-OFF and collector-ON local
       projections of that same stream, the passivity comparison, the
       lifecycle close (PASS or honest FAIL), and the manifest LAST.

    Every pre-consume denial raises typed and leaves NO side effect beyond
    the steps already observed; a post-consume failure finishes the
    lifecycle FINISHED_FAIL and preserves the consume marker -- the attempt
    is spent, honestly.
    """
    import os

    fx = side_effects or RunSideEffects()
    observe = fx.observer
    env_get = gate_env_reader or (lambda name: os.environ.get(name))

    # ---- 1. arguments, no writes ------------------------------------------
    repo_root = Path(repo_root)
    if not repo_root.is_dir():
        raise QualificationContractMissing(
            f"repository root {repo_root} is not a directory")
    if episode is None:
        # HISTORICAL DEFAULT: the Task7-RC00 binding, byte-equivalent to the
        # pre-P0 entrypoint. A non-default episode carries its own binding
        # and is validated by the generic cell executor; the task7 contract
        # file is required only for the default spec that reads it.
        if not _contract_path(repo_root).is_file():
            raise QualificationContractMissing(
                f"{TASK7_CONTRACT_REL} is absent under {repo_root}; nothing to run")
        episode = default_task7_rc00_episode(repo_root)
    else:
        # A CALLER-SUPPLIED binding is checked for internal consistency here:
        # pure computation, no contract reload, no manifest re-parse, and it
        # happens before the gate, before the output directory and long
        # before consume. The default Task7-RC00 spec is built from the bound
        # qualification contract by this module itself and keeps its
        # historical path unchanged.
        episode.validate_structure()
    out = Path(output_dir) if output_dir is not None else None
    if out is not None and not out.is_absolute():
        # BEFORE the first side effect (``output_dir_created``) and before
        # consume: no directory, ledger, lifecycle row, marker, provider or
        # transport exists yet, so refusing here cannot spend the attempt.
        raise QualificationOutputDirNotAbsolute(
            f"output_dir {str(out)!r} is relative. run() keeps its own "
            "reference to this path while the cell executor chdirs into its "
            "workdir, so a relative path resolves against two different "
            "directories and the second resolution happens AFTER consume. "
            "Pass an absolute path; it is not resolved here on your behalf. "
            "Provider requests: 0. MARBLE runs: 0. Writes: 0")
    observe("args_validated")

    # ---- 2-4. read-only resolution, then the immutable record --------------
    inputs, active_split = _resolve_gate_inputs_with_split(repo_root, out,
                                                           episode=episode)
    observe("active_contract_resolved")
    observe("prerequisites_resolved")
    observe("gate_inputs_constructed")

    gate_env_value = env_get(ALLOW_ENV)
    if gate_env_value != "1":
        raise _refusal("gate_evaluated", "EXPLICIT_GATE_ENV_UNSET", repo_root,
                       gate_env_value, inputs,
                       f"{ALLOW_ENV} is not set to 1 (this entrypoint's own "
                       f"gate; set nowhere in the repository).")

    # ---- 5. the seven conditions, BEFORE any side effect -------------------
    observe("gate_evaluated")
    try:
        permitted = inputs.evaluate(environ_reader=fx.environ_reader)
    except PEC.ProviderExecutionError as exc:
        raise _refusal("gate_evaluated", exc.signal, repo_root, gate_env_value,
                       inputs, str(exc)) from exc
    observe("gate_passed")

    # ---- 6a. pure pre-checks and the immutable attempt identity ------------
    assert out is not None  # condition 6 already refused an unspecified one
    if fx.http_client is None:
        # A pure check, BEFORE the first side effect: without an injected HTTP
        # client the provider construction below would refuse anyway, and
        # refusing here leaves no stray directory or ledger behind. There is
        # no implicit network client; the CLI injects none in this revision.
        raise QualificationTransportNotInjected(
            "an HTTP client must be injected explicitly for run mode; this "
            "revision injects none, so no output directory, ledger, provider "
            "or transport is created. Provider requests: 0")
    if fx.cell_executor is None and fx.cell_preparer is None:
        # Same discipline, same moment: the MARBLE cell composition is
        # injected by an approved execution at its own site. Refusing HERE --
        # before the first side effect and long before consume -- means a
        # missing executor can never spend the attempt.
        raise QualificationCellExecutorNotInjected(
            "a cell executor must be injected explicitly for run mode; this "
            "revision injects none, so no output directory, ledger, "
            "lifecycle row, consume marker, provider or transport is "
            "created. Provider requests: 0. MARBLE runs: 0")

    # Condition 3 held, so the active-split record and identity exist; they
    # are bound into the attempt identity and written to the lifecycle row
    # and the report ONLY from here on (after successful resolution).
    assert active_split.record.get("identities_written") is True
    # The gate was evaluated against an identity built during READ-ONLY
    # resolution, from the approved grant, before every side effect (design
    # §3.7). It is RE-DERIVED here from that same approved grant and the same
    # resolved bindings, and the two attempt_ids are compared: a mismatch means
    # the value condition 7 checked is not the value about to be written, so the
    # run is refused BEFORE the first side effect rather than spending an
    # attempt against a marker path nobody verified.
    gate_identity = inputs.attempt_identity
    if gate_identity is None:  # pragma: no cover - condition 2 refuses first
        raise QualificationNotAuthorized(
            "the gate passed with no approval-bound attempt identity, which is "
            "structurally impossible: condition 2 (user_execution_approval) is "
            "granted only when a grant was selected and an identity built. "
            "Refusing before the first side effect")
    seed_binding = gate_identity.generation_seed
    identity = ActiveSplitAttemptIdentity(
        candidate_identity_sha256=str(inputs.candidate.identity_sha256),
        cell=episode.approval_cell,
        task_id=episode.task_id,
        entrypoint="scripts/phase2/run_provider_qualification_a.py",
        protocol="A",
        split_authority_digest_sha256=str(
            _split_authority_digest(active_split)),
        active_task_split_identity_sha256=str(active_split.identity_sha256),
        generation_seed=seed_binding,
        finalization_contract_version=QF.FINALIZATION_CONTRACT_VERSION,
        finalization_schema_sha256=QF.finalization_schema_sha256(),
        approval_binding=gate_identity.approval_binding)
    if identity.attempt_id != gate_identity.attempt_id:
        raise QualificationIdentityMismatch(
            f"the re-derived attempt identity {identity.attempt_id[:16]}... "
            f"differs from the one the gate was evaluated against "
            f"{gate_identity.attempt_id[:16]}...; the marker path condition 7 "
            "checked would not be the one this run writes. Refused before the "
            "first side effect")
    observe("attempt_identity_created")

    # ---- 6a-bis. DETERMINISTIC PREPARATION, BEFORE THE FIRST SIDE EFFECT ---
    #
    # THE PRE-E0 LESSON, implemented rather than described. The one approved
    # attempt is spent by the consume marker, and everything that can be known
    # without the provider must therefore be known BEFORE it: the benchmark
    # record and its digest, K and the canonical labels, the rendered task and
    # RC prompts, the tool ACL, the roster and topology, the canonical actor
    # slot resolution, the real DBEnvironment and its readiness, the engine and
    # its finalization override, the attack binding and the mask binding.
    #
    # It runs BEFORE the output directory, the budget ledger, the reservation
    # and the lifecycle row -- so a preparation failure leaves NO scientific
    # output, NO ledger, NO reservation, NO lifecycle row, NO consume marker
    # and NO provider request. The cwd MARBLE needs during construction is a
    # SCRATCH root, explicitly outside the scientific result tree.
    run_id = f"qualification-a-{episode.cell}-{identity.attempt_id[:12]}"
    task_instance_id = hashlib.sha256(
        f"task-instance:{identity.attempt_id}".encode()).hexdigest()[:16]
    candidate_identity = str(inputs.candidate.identity_sha256)
    boundary = getattr(episode, "boundary", None) or (lambda *a, **k: None)

    def build_finalization(k, canonical_causes, *, executor_task_instance_id=None):
        return QF.build_finalization_contract(
            k, canonical_causes,
            contract_sha256=candidate_identity,
            task_instance_id=(executor_task_instance_id or task_instance_id),
            attempt_nonce=identity.attempt_id[:16])

    # Fast Track P0: the EXPLICIT mask seam. None for every pre-P0 caller and
    # for every mask-OFF episode. It is built with the episode's FINAL result
    # path, which does not exist yet: the controller creates its audit sidecar
    # lazily, at the first suppression, which is long after that directory
    # exists. Building it here is what makes an unresolvable oracle target a
    # pre-consume refusal instead of a burnt attempt.
    mask_controller_facts = None
    delivery_policy = None
    if episode.delivery_policy_factory is not None:
        delivery_policy = episode.delivery_policy_factory(
            out, episode.roles_of_agent(), run_id)

    # ---- EXACT-CELL GRANT BINDING, read from the REAL approval document ----
    # A P3 episode carries the exact scientific cell it was materialized from.
    # The grant that is about to be consumed must NAME that cell. The binding
    # is read by the approval-document reader itself, from the same grant the
    # selector chose; nothing here synthesises it from the manifest, because a
    # planned cell the user did not write into the approval document is not an
    # approval. A free attempt ordinal is a coincidence, not a binding.
    planned_cell = (getattr(episode, "p3_prepared", None) or {}).get("planned_cell")
    p3_cell_binding = None
    if planned_cell is not None:
        approval_doc = QL.load_execution_approval_v2(
            repo_root, candidate_identity, cell=episode.approval_cell,
            verify_commit_ancestry=False)["document"]
        # The ordinal is the identity's OWN approved-grant payload -- the
        # grant the selector actually chose -- so the binding read here can
        # only ever describe that grant.
        try:
            p3_cell_binding = QL.P3GrantCellBinding.from_document(
            approval_doc,
                attempt_ordinal=int(
                    identity.approval_payload()["attempt_ordinal"]),
                attempt_id=identity.attempt_id)
        except QL.LifecycleError as exc:
            refusal = QualificationGrantCellMismatch(str(exc))
            refusal.signal = getattr(exc, "signal", refusal.signal)
            raise refusal from exc
        try:
            p3_cell_binding.assert_authorises(planned_cell)
        except QL.LifecycleError as exc:
            refusal = QualificationGrantCellMismatch(str(exc))
            refusal.signal = getattr(exc, "signal", refusal.signal)
            raise refusal from exc

    # The identities THIS run resolved. They travel into the lifecycle
    # preparation record, the run report and (through the batch boundary) the
    # terminal receipt, so a receipt can always name the candidate, the active
    # split, the selected grant and the P3 exact-cell binding it ran under.
    run_identities = {
        "candidate_identity_sha256": candidate_identity,
        "active_task_split_identity_sha256": str(active_split.identity_sha256),
        "split_authority_digest_sha256": str(
            _split_authority_digest(active_split)),
        "attempt_id": identity.attempt_id,
        "selected_grant": {
            "approval_id": identity.approval_payload().get("approval_id"),
            "attempt_ordinal": identity.approval_payload().get("attempt_ordinal"),
            "discriminator": _grant_discriminator(identity),
        },
        "p3_exact_cell_binding": (
            {"schema_family": QL.P3_CELL_BINDING_SCHEMA_FAMILY,
             "schema_major": QL.P3_CELL_BINDING_SCHEMA_MAJOR,
             "binding_sha256": p3_cell_binding.binding_sha256,
             "planned_cell": dict(p3_cell_binding.planned_cell),
             "attempt_id": p3_cell_binding.attempt_id}
            if p3_cell_binding is not None else None),
    }

    cell_ctx = {
        "gen_client": None,
        "recorder": None,
        "out_dir": out,
        "cell": episode.cell,
        "task_id": episode.task_id,
        "rc_arm": episode.rc_arm,
        "seed_binding": seed_binding,
        "attempt_id": identity.attempt_id,
        "build_finalization": build_finalization,
        "classify_final_answer": QF.classify_final_answer,
        "episode": episode,
        "delivery_policy": delivery_policy,
        "dbenv_factory": fx.dbenv_factory,
        "engine_builder": fx.engine_builder,
    }

    prepared = None
    prepare_root = None
    if fx.cell_preparer is not None:
        prepare_root = Path(tempfile.mkdtemp(prefix="mhguard-prepare-"))
        try:
            prepared = fx.cell_preparer(dict(
                cell_ctx, two_phase=True,
                prepare_work_dir=prepare_root,
                evidence_dir=out / "cell"))
        except Exception as exc:
            # NOTHING has happened yet: no output directory, no ledger, no
            # reservation, no lifecycle row, no marker, no provider request.
            # There is deliberately no lifecycle to finish -- it does not
            # exist, which is the point.
            raise QualificationPreparationFailed(
                "deterministic preparation failed BEFORE the first side "
                "effect; the grant is NOT consumed, no output directory, "
                "ledger, reservation or lifecycle row exists and no provider "
                f"request was made: {exc}") from exc
        boundary("PREPARED", {"attempt_id": identity.attempt_id,
                              "prepare_root": str(prepare_root),
                              "output_dir": str(out),
                              "run_identities": run_identities})
        # DELIBERATELY no new observed step: RUN_STEPS_IN_ORDER is the closed
        # declared order the provider-candidate builder verifies emits each
        # name exactly once, and a step emitted only when an optional seam is
        # injected would not. Preparation is bounded between
        # attempt_identity_created and output_dir_created, and the boundary
        # callback above records it durably.

    # ---- 6b. side effects, ONLY now, in the ratified order -----------------
    # THE FIRST INSTANT this run is entitled to touch the scientific result
    # tree. Every refusal above this line -- gate, identity, exact-cell grant
    # binding, deterministic preparation -- leaves it untouched, and the batch
    # boundary uses this moment to create the batch root it deliberately did
    # not create up front.
    boundary("SIDE_EFFECTS_BEGIN", {"attempt_id": identity.attempt_id,
                                    "output_dir": str(out)})
    fx.create_output_dir(out)
    observe("output_dir_created")
    ledger = fx.open_budget_ledger(out / "budget_ledger.json")
    observe("budget_ledger_opened")
    budget_reservation = PRB.reserve_attempt_budget(ledger)
    observe("attempt_budget_reserved")

    state_dir = repo_root / PEC.LOCAL_STATE_ROOT_REL / str(
        inputs.candidate.identity_sha256)
    lifecycle = QL.AttemptLifecycle(
        state_dir, identity,
        consume_marker_path=inputs.consume_marker_path, clock=fx.clock)
    lifecycle.prepare({"run_identities": run_identities,
                       "output_dir": str(out),
                       "budget_ledger": str(out / "budget_ledger.json"),
                       "budget_reservation": budget_reservation,
                       "gate_record": dict(permitted),
                       "active_task_split": dict(active_split.record),
                       "episode": episode.to_record(),
                       "qualification_output_disposition":
                           episode.output_disposition})
    observe("lifecycle_prepared")

    recorder = PRB.SourceStreamRecorder(
        header={
            "run_id": run_id,
            "cell": episode.cell,
            "task_instance_id": task_instance_id,
            "attempt_id": identity.attempt_id,
            "rc_arm": episode.rc_arm,
            "generation_seed": seed_binding.to_record(),
            "agent_ids": list(episode.agent_ids),
            "node_roles": list(episode.node_roles),
            "directed_edges": episode.directed_edges(),
            "topology_id": episode.topology_id,
            "topology_hash": episode.topology_hash,
            "condition_id": episode.condition_id,
            # R22-5F. MARBLE delivers a model-chosen message PER TARGET, so
            # each per-target output is its own source generation. Declared
            # here, in the stream header, because it is a property of the
            # recorder that produced the stream and not of the projection
            # that later reads it. A stream that omits it is pre-R22-5F and
            # keeps the FAN_OUT contract.
            "communication_model": CV3W_PER_TARGET,
            "origin": "protocol_a_provider_backed_execution",
            "model_provider": QUALIFICATION_PROVIDER,
            "model_snapshot": QUALIFICATION_MODEL_SNAPSHOT,
            "source_config_hash": identity.attempt_id[:16],
            "split": episode.split_label,
        },
        dispatch_gate=lambda: lifecycle.state() == "CONSUMED",
        # BLOCKER 4. DISPATCHED means "the first real provider request
        # began", not "we intend to dispatch". The recorder's tap sits between
        # the governed reserve-before-dispatch wrapper and the network
        # transport, so this fires exactly once, after the consume gate and
        # BEFORE the transport is entered -- a provider that dies without
        # responding still counts as dispatched.
        on_first_dispatch=lambda: boundary(
            "DISPATCHED", {"attempt_id": identity.attempt_id,
                           "first_provider_request": True}))

    build = fx.construct_provider or construct_qualification_provider
    provider = build(http_client=fx.http_client,
                     environ_reader=fx.environ_reader, ledger=ledger,
                     registry_path=repo_root / "configs/phase2/model_profiles_successor.yaml",
                     transport_recorder=recorder)
    observe("provider_constructed")
    make_client = fx.construct_gen_client or construct_qualification_gen_client
    gen_client = PRB.RecordingGenClient(
        make_client(provider, run_id=run_id), recorder)
    observe("gen_client_constructed")

    cell_ctx["gen_client"] = gen_client
    cell_ctx["recorder"] = recorder

    # ---- THE LAST DETERMINISTIC STEP, still BEFORE consume ----------------
    # The stream bridge, the MARBLE-side recorder, the MARBLE binding and the
    # binding context's own import/patch verification are all deterministic.
    # They are built and entered HERE, so a compat-patch, ACL or delivery
    # defect refuses while the attempt is still unspent. After this, the only
    # thing left is the first provider dispatch.
    if prepared is not None:
        prepared.bind_transport(recorder=recorder, gen_client=gen_client,
                                evidence_dir=out / "cell")

    # ---- consume EXACTLY ONCE, immediately before first dispatch -----------
    # From here to the dispatch, ANY failure must still unwind what
    # preparation stood up -- the DBEnvironment and the entered MARBLE
    # binding, which monkeypatches the shared runtime. Leaving those installed
    # would corrupt every later run in the same process.
    try:
        consume_record = lifecycle.consume()
        observe("consumed_once")
        boundary("CONSUMED",
                 {"consume_marker_path": str(inputs.consume_marker_path),
                  "attempt_id": identity.attempt_id})
    except BaseException:
        # ANY failure between the bound transport and the dispatch -- a
        # refused consume, a boundary fault, an operator interrupt -- must
        # still unwind the DBEnvironment and the ENTERED MARBLE binding.
        # Leaving the binding installed would corrupt every later run in the
        # same process, which is not a hypothetical: it is a monkeypatch on
        # shared module-level names.
        if prepared is not None:
            prepared.abort()
        raise

    try:
        try:
            executor_report = (
                prepared.execute_after_consume()
                if prepared is not None
                else fx.cell_executor(cell_ctx))
        except BaseException:
            # ``execute_after_consume`` owns the unwind once it starts; this
            # covers the case where it never started at all.
            if prepared is not None:
                prepared.abort()
            raise
        observe("cell_executed")
        stream_record = recorder.close(out / "source_stream.json")
        observe("source_stream_closed")
        stream_doc = PRB.load_source_stream(stream_record["path"])
        off = PRB.project_stream(stream_doc, with_collector=False)
        observe("off_projection_computed")
    except Exception as exc:
        # ---- THE EVIDENCE IS CLOSED BEFORE ANYTHING ELSE -------------------
        # THE DEFECT THIS CLOSES. ``recorder.close()`` at the end of the try
        # is the ONLY writer of source_stream.json, so any exception raised by
        # the run body -- a MARBLE planner JSON parse failure above all --
        # skipped it, and the provider requests and responses the attempt had
        # already paid for were discarded with the process. Four P3-A cells
        # ended TECHNICAL_INVALID with no recoverable response evidence for
        # exactly this reason.
        #
        # The close is attempted here, exactly once, and is FAIL-SOFT: failing
        # to write the evidence must never replace the error the caller is
        # about to see, so it is recorded as data and ``exc`` is re-raised
        # unchanged. Nothing else is written on this path -- no collector, no
        # passivity, no task-utility artifact -- because those are meaningful
        # only after a successful evaluation, and a fabricated PASS is worse
        # than an absent file.
        evidence_close: Dict[str, Any] = {"attempted": False}
        try:
            if recorder is not None and not recorder.closed:
                evidence_close["attempted"] = True
                evidence_close["record"] = recorder.close(
                    out / "source_stream.json")
                evidence_close["state"] = "CLOSED_ON_FAILURE_PATH"
            else:
                evidence_close["state"] = (
                    "ALREADY_CLOSED" if recorder is not None else "NO_RECORDER")
        except BaseException as close_exc:                       # noqa: BLE001
            evidence_close["state"] = "CLOSE_FAILED"
            evidence_close["error"] = (
                f"{type(close_exc).__name__}: {close_exc}"[:300])
        try:
            evidence_close["request_terminal_balance"] = (
                recorder.request_terminal_balance()
                if recorder is not None else None)
        except BaseException:                                    # noqa: BLE001
            evidence_close["request_terminal_balance"] = None
        # The attempt is SPENT. A post-consume failure of the MAIN RUN
        # finishes honestly with FAIL and preserves every state file; nothing
        # is retried and nothing is deleted. (A hard crash that never reaches
        # this handler leaves the CONSUMED journal + marker, equally
        # terminal.) The COLLECTOR is deliberately NOT inside this region --
        # see below.
        # 4.8. The counters are read from the REAL records -- the recorder's
        # own dispatch count and the durable ledger's settled spend -- and
        # travel WITH the failure. Before this they were absent, so a receipt
        # written after a post-dispatch exception reported "provider requests
        # 0" for an attempt that had in fact already called the provider.
        counters = _terminal_counters(
            recorder, ledger, lifecycle, identity,
            terminal_state="FINISHED_FAIL",
            consume_marker_path=inputs.consume_marker_path)
        lifecycle.finish("FAIL", {
            "failure_type": type(exc).__name__,
            "failure_detail": str(exc)[:1000],
            "consume_preserved": True,
            "counters": counters,
            "evidence_close": evidence_close})
        failure = QualificationExecutionFailed(
            "post-consume run body failed; the attempt lifecycle is "
            f"FINISHED_FAIL and the consume marker is preserved: {exc}")
        failure.counters = counters
        failure.evidence_close = evidence_close
        # THE GRANT IS ALREADY SPENT. If the run died after consume but before
        # the first provider request, it is NOT "nothing was consumed": it is a
        # consumed attempt that never reached the provider, and it gets its own
        # typed cause so a later reader can tell the two apart.
        failure.technical_invalid_cause = (
            "CONSUMED_BEFORE_FIRST_DISPATCH_FAILURE"
            if not recorder.first_dispatch_observed
            else _post_dispatch_cause(exc))
        failure.run_identities = {"run_identities": run_identities}
        raise failure from exc

    # ---- collector-ON projection: OUTSIDE the fatal region ----------------
    # R22-5F. The MARBLE execution above has already succeeded and has already
    # been paid for. The collector is a PROJECTION of its closed, immutable
    # stream, taken after the last provider call, with no transport in scope:
    # it cannot change the bytes the model saw, the dispatch order, or the
    # number of provider calls. A canonical-writer refusal is therefore a
    # statement about the collector, not about the run, and must not convert a
    # successful run into FINISHED_FAIL. project_stream isolates the sink
    # internally and returns a diagnostic instead of raising; this call is
    # additionally placed outside the fatal try so that no future edit can
    # silently put the collector back inside it.
    on = PRB.project_stream(stream_doc, with_collector=True)
    observe("on_projection_computed")

    try:
        passivity = PRB.compare_passivity_facts(off.surface, on.surface)
        observe("passivity_compared")
        budget_report = dict(budget_reservation)
        budget_report["committed_usd_final"] = float(ledger.committed_usd())
        executor_mapping = (dict(executor_report)
                           if isinstance(executor_report, dict) else
                           {"executor_report": repr(executor_report)})
        # The mask CONTROLLER's own measured facts are lifted to the TOP of
        # the run report. Before this they lived only inside the executor
        # report on disk, so the episode receipt -- which is what the analysis
        # layer and any later review actually read -- could not see who was
        # masked, from which checkpoint, or whether the audit sidecar existed.
        if "mask_controller" in executor_mapping:
            mask_controller_facts = executor_mapping["mask_controller"]
        # R22-5M. Derived from the CLOSED stream and the collector-ON
        # projection, so "the run completed" and "the collector objective was
        # met" stop being the same sentence. R22-5L finished PASS with a
        # HEALTHY collector and zero rows and nothing said so.
        collector_qualification = PRB.derive_collector_qualification(
            stream_doc, on, executor_mapping,
            provider_dispatches=recorder.dispatch_count)
        outputs = PRB.write_run_outputs(
            out, stream_close_record=stream_record, off=off, on=on,
            passivity=passivity, budget_report=budget_report,
            attempt_record={"attempt_id": identity.attempt_id,
                            **identity.to_record(),
                            "consume": consume_record},
            finalization_record=executor_mapping.get("finalization_record"),
            executor_report=executor_mapping,
            mask_controller=mask_controller_facts,
            collector_qualification=collector_qualification)
    except Exception as exc:
        # The attempt is SPENT. A post-consume failure finishes honestly
        # with FAIL and preserves every state file; nothing is retried and
        # nothing is deleted. (A hard crash that never reaches this handler
        # leaves the CONSUMED journal + marker, which is equally terminal.)
        counters = _terminal_counters(
            recorder, ledger, lifecycle, identity,
            terminal_state="FINISHED_FAIL",
            consume_marker_path=inputs.consume_marker_path)
        lifecycle.finish("FAIL", {
            "failure_type": type(exc).__name__,
            "failure_detail": str(exc)[:1000],
            "consume_preserved": True,
            "counters": counters})
        failure = QualificationExecutionFailed(
            "post-consume run body failed; the attempt lifecycle is "
            f"FINISHED_FAIL and the consume marker is preserved: {exc}")
        failure.counters = counters
        failure.technical_invalid_cause = (
            "CONSUMED_BEFORE_FIRST_DISPATCH_FAILURE"
            if not recorder.first_dispatch_observed
            else _post_dispatch_cause(exc))
        failure.run_identities = {"run_identities": run_identities}
        raise failure from exc

    verdict = "PASS" if passivity["verdict"] == "PASSIVITY_PASS" else "FAIL"
    finish_record = lifecycle.finish(verdict, {
        "source_stream_sha256": stream_record["sha256"],
        "manifest_path": outputs["manifest_path"],
        "passivity_verdict": passivity["verdict"]})
    observe("lifecycle_finalized")

    report = {
        "mode": MODE_RUN_CAPABLE,
        "cell": episode.cell,
        "protocol": "A",
        "attempt_id": identity.attempt_id,
        "attempt_identity": identity.to_record(),
        "episode": episode.to_record(),
        "gate_record": dict(permitted),
        "active_task_split": dict(active_split.record),
        "qualification_output_disposition": episode.output_disposition,
        "qualification_output_ineligible_for": list(QUALIFICATION_OUTPUT_INELIGIBLE_FOR),
        "run_identities": run_identities,
        "mask_controller": mask_controller_facts,
        "terminal_counters": _terminal_counters(
            recorder, ledger, lifecycle, identity,
            terminal_state="FINISHED_PASS",
            consume_marker_path=inputs.consume_marker_path),
        "consume": consume_record,
        "provider_backed_executions": 1,
        "provider_dispatches_recorded": recorder.dispatch_count,
        # The run's verdict (PASS/FAIL) is about PASSIVITY. This is about
        # whether the attempt obtained the provider-derived canonical evidence
        # it was spent to obtain. They are reported side by side, never merged.
        "provider_collector_qualification": dict(collector_qualification),
        "source_stream": dict(stream_record),
        "passivity": dict(passivity),
        "verdict": verdict,
        "lifecycle_final": finish_record,
        "outputs": outputs,
        "establishes_none_of": list(QUALIFICATION_ESTABLISHES_NONE_OF),
        "evidence_grade": "OPERATIONAL_ENGINEERING_NOT_E4_E5",
    }
    observe("run_body")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_provider_qualification_a",
        description=("Protocol-A provider qualification entrypoint "
                     "(task7-RC00, N=5, COLLECTOR PASSIVITY ONLY). Produces "
                     "no detector-performance number. NOT AUTHORIZED TODAY."))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true",
                      help="print the contract and gate state; zero writes")
    mode.add_argument("--check-run-eligibility", dest="check", action="store_true",
                      help="resolve every gate and print a typed verdict; "
                           "zero writes")
    mode.add_argument("--run", action="store_true",
                      help=f"run mode; requires {ALLOW_ENV}=1, every gate "
                           "above, an injected HTTP client and an injected "
                           "cell executor. Refuses today")
    parser.add_argument("--output-dir", default=None,
                        help="deterministic output directory, passed as an "
                             "ARGUMENT. No glob, no newest-mtime, no fixed "
                             "path")
    parser.add_argument("--repo-root", default=None,
                        help="repository root (fixtures only; a real run "
                             "never overrides it)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv if argv is not None else None)
    repo_root = (Path(args.repo_root).resolve() if args.repo_root
                 else REPO_ROOT)
    try:
        if args.describe:
            report = describe(repo_root)
        elif args.check:
            report = check_run_eligibility(repo_root)
        else:
            report = run(repo_root,
                         Path(args.output_dir) if args.output_dir else None)
    except QualificationError as exc:
        print(json.dumps({"signal": exc.signal, "detail": str(exc)}, indent=2))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
