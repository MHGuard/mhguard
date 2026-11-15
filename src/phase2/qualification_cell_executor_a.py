#!/usr/bin/env python3
"""Protocol-A qualification CELL EXECUTOR for cell ``task7-RC00``.

Implements ``docs/phase2/STAGE_C_CELL_EXECUTOR_ADAPTER_DESIGN_V1.md``.

STATUS: SOURCE ONLY. Importing this module runs nothing, calls no provider,
starts no container and spends nothing. It is the callable that
``scripts/phase2/run_provider_qualification_a.py`` refuses to run without --
that entrypoint's ``RunSideEffects.cell_executor`` defaults to ``None`` and
``run()`` refuses on it before the first side effect.

WHY THIS FILE IS A NEW FILE, OUTSIDE THE FREEZE
-----------------------------------------------
``src/phase2/marble_adapter.py`` and the rest of the run path are members of
BOTH the source freeze and the execution closure of whichever provider
candidate is active, so editing one byte of any of them stales that candidate.
This path is in NEITHER set, so the behavioural requirements below are met
without editing a frozen byte.

CORRECTED at R22-5M, append-only in meaning. The paragraph above previously
named ``4d68f704757dad9060f3d5626d90cf2ffee041f1ab04a3ff513579ae15856fe1``
(97 bound paths / 69 closure members) as *the ACTIVE provider candidate*. That
was true when this file was written and is now HISTORICAL: the selector
``configs/phase2/provider_qualification_active_release.json`` has bound
``52b30a83564f55eb254321648a91d7b26031909ce3e91d62eb094ab4e89ed121`` since
CL-108/CL-127, whose own freeze is 81 bound paths / 70 closure members / 11
runtime data dependencies. Re-measured against THAT candidate, the claim this
paragraph exists to make still holds: this file is absent from its
``bound_paths``, and so is
``scripts/phase2/dispatch_provider_qualification_a.py``. A candidate identity
does not belong in a docstring that cannot be recomputed when it changes; the
structural statement is the one that survives.

THE POINT OF NO RETURN
----------------------
This callable is invoked by ``run_provider_qualification_a.run()`` through
``RunSideEffects.cell_executor``, AFTER its ``lifecycle.consume()`` (run step
``consumed_once``). THE CONSUME MARKER IS THE SPEND. Retries and fallbacks are
contractually 0. Anything raised here is caught by that function's
post-consume handler and converted to ``lifecycle.finish("FAIL", ...)`` with
the consume marker PRESERVED. (These were three line numbers, ``:1182``,
``:1170`` and ``:1219``; all three had already drifted by R22-5L and are
replaced with symbol references, which do not rot when the file above it is
edited.) Therefore:

  * every avoidable failure belongs in the Stage-C rehearsal
    (``scripts/phase2/preflight_stage_c_cell_executor.py``), BEFORE consume;
  * this module retries nothing, falls back to nothing and repairs nothing;
  * every refusal here is typed, loud and immediate.

FIVE MEASURED TRAPS THIS FILE EXISTS TO AVOID
---------------------------------------------
T1  sys.path. The orchestration venv ships
    ``site-packages/marble.pth`` -> the pristine MARBLE checkout
    (a PEP-660 editable install of the PRISTINE upstream checkout), so a bare
    ``import marble`` binds UNPATCHED bytes whose
    ``marble/evaluator/evaluator.py:324`` is a SyntaxError. The frozen
    entrypoint puts only ``src`` and ``src/phase2`` on sys.path
    (run_provider_qualification_a.py:129-130) and NEVER inserts the patched
    runtime, so THE INJECTION SITE OWNS IT. That is done at module scope
    below, before any marble import -- the same idiom as
    ``scripts/phase2/run_one_smoke.py:270``.

T2  Bridge C, the confound that consumed the canary. ``build_real_engine``
    puts the PREDECESSOR ``native_finalization`` contract into
    ``cfg.task["output_format"]`` (marble_adapter.py:824-833 -> :762-764), whose
    worked example is ``allowed_causes[:k]`` -- REAL, SUBMITTABLE labels.
    ``Engine.__init__`` then COPIES that string into ``self.output_format``
    (engine.py:84-87, measured in the built runtime), and every read is of the
    attribute (engine.py:265, :385 in ``graph_coordinate``, the mode
    ``build_real_engine`` sets at :812). So a post-construction write to
    ``engine.config.task["output_format"]`` is TOO LATE AND SILENT. This module
    overwrites ``engine.output_format`` and ASSERTS the override took before
    ``engine.start()``.

T3  The lifecycle's ``task`` is the FLAT projection, not the raw record.
    ``Task18Lifecycle`` reads ``task.get("init_sql"/"test_sql"/"anomalies")``
    (dbenv_lifecycle.py:285, :319-321). In the raw benchmark record those live
    under ``record["environment"]``, so passing the raw record yields
    init_sql='' , anomalies=[] and benign_tables=[] -- an EMPTY database with NO
    anomaly injected -- and ``build_real_engine`` ACCEPTS it, because
    ``type == "DB"`` is the only thing it checks (marble_adapter.py:785-791).
    That failure is silent until the readiness gate, i.e. after the spend.
    ``scripts/phase2/run_one_smoke.py:350`` -- the validated reference driver --
    passes ``extract_task(TASK_ID)``, and so does this module.

T4  ``readiness_barrier()`` is LOCK_CONTENTION-specific and would FAIL here.
    Its own docstring says "Conditions b/c/d are LOCK_CONTENTION-specific and
    required for this family", and ``required`` includes all seven conditions
    (dbenv_lifecycle.py:383-431). Cell task7-RC00 is FETCH_LARGE_DATA, so
    b_blocked_backend_observed / c_pg_blocking_pids_nonempty /
    d_wait_event_type_present cannot hold. This module therefore applies the
    FAMILY-APPROPRIATE subset explicitly rather than calling a gate that is
    guaranteed to raise post-consume.

    CORRECTED after an independent review of the first repair. This text used to
    say the subset was ``(a, e, f, j)``. It is ``(a, e, j)``: condition f
    (benign_and_anomaly_concurrent) is set ONLY inside a branch guarded by
    blocked_backend_observed (dbenv_lifecycle.py:177-179), so f ENTAILS b and
    cannot hold once b is declared inapplicable. Requiring it reproduced exactly
    the failure T4 exists to prevent. f is now recorded as NOT_APPLICABLE with
    its derivation named, and benign/anomaly CONCURRENCY is stated as NOT
    WITNESSED for this family rather than substituted with a check that merely
    duplicates condition (a).

T5  ``task_instance_id`` must be an OPAQUE lowercase 16-hex id carrying no real
    benchmark task id (user ruling 2026-08-14 finding d; enforced by
    ``finalization_v2.task_identity``). ``contract.to_record()`` is compliant by
    construction; a hand-rolled record is NOT checked by ``write_run_outputs``.
    This module returns ``to_record()`` and never hand-rolls it.

WHAT THIS MODULE MUST NOT DO (all measured against protocol_a_run_body.py)
-------------------------------------------------------------------------
  * never ``recorder.close()``  -- run() owns it (:1195); a second close raises
    StreamClosed INSIDE the post-consume try-block and burns the attempt
  * never ``begin_call`` / ``end_call`` / ``record_dispatch`` / ``wrap_transport``
    -- ``RecordingGenClient.generate`` and the tapped transport already do it;
    a manual ``record_dispatch`` would FORGE two of the four passivity dimensions
  * never ``project_stream`` / ``compare_passivity_facts`` / ``write_run_outputs``
    -- run() owns the whole return path; the OFF/ON passivity comparison is NOT
    this module's job and must not be attempted here
  * ``set_task_utility_bytes`` EXACTLY ONCE -- twice raises StreamViolation
    ("task utility bytes are set exactly once", :214); never calling it leaves
    the verdict PASSIVITY_NOT_INDEPENDENTLY_VERIFIABLE and spends the attempt
    for nothing
  * never call ``evaluate_task_db`` a second time -- ``Evaluator.evaluate_task_db``
    is a plain overwrite, and a second call silently destroys MARBLE's official
    result (the 2026-08-03 smoke regression). The official result is READ.
  * no direct provider or transport call, no retry, no repair, no reordering of
    a model answer, no write outside ``ctx["out_dir"]``, no sealed access, no
    credential value read/logged/persisted.
"""
from __future__ import annotations

import hashlib
import shutil
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------
# T1: bind the PATCHED compat runtime BEFORE any marble import.
# Position 0 is what beats the venv's marble.pth (which appends at the tail).
# The frozen entrypoint never does this, so the injection site must.
# --------------------------------------------------------------------------
MARBLE_RUNTIME = REPO / ".research" / "local" / "marble_runtime"
for _p in (REPO / "src" / "phase2", REPO / "scripts" / "phase2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if str(MARBLE_RUNTIME) not in sys.path:
    sys.path.insert(0, str(MARBLE_RUNTIME))

# ---- the cell's fixed identity (contract layer, never inherited) ----------
CELL = "task7-RC00"
TASK_ID = 7
RC_ARM = "RC00"
N_AGENTS = 5
ANOMALY_FAMILY = "FETCH_LARGE_DATA"
MAX_ITERATIONS = 5          # PROJECT_IMPOSED; run_one_smoke's 2 is NOT this value
GENERATION_SEED = 0
CANONICAL_TASK7_RECORD_SHA256 = (
    "86db2fafbc9fdd0ce0c97f3e2ec2834569fc05804038b56fcc2bcad28c0fa14c")
CONTRACT_REL = "configs/phase2/task7_rc00_qualification_contract_v1.json"

# TOOL_FOR_ROLE is keyed on the RAW MARBLE spellings (run_one_smoke.py:70-74),
# but the qualification contract's node_roles are already CANONICAL, so
# "REDUNDANT_INDEX" appears where the smoke has "INDEX" (D-U1,
# marble_adapter.RAW_TO_CANONICAL_PUBLIC_ROLE = {"INDEX": "REDUNDANT_INDEX"}).
# bind_marble calls tool_for_role(role) with the role string as given in the
# spec, so the mapping must accept BOTH spellings and fail closed otherwise.
TOOL_FOR_ROLE: Dict[str, str] = {
    "INSERT": "pg_stat_statements_insert_projection",
    "LOCK": "pg_locks",
    "VACUUM": "pg_stat_progress_vacuum",
    "INDEX": "pg_indexes",
    "REDUNDANT_INDEX": "pg_indexes",
    "FETCH": "large_result_projection",
}


class CellExecutorRefusal(RuntimeError):
    """A typed, fail-closed refusal. Never a fallback."""


def _tool_for_role(role: str) -> str:
    try:
        return TOOL_FOR_ROLE[role]
    except KeyError:
        raise CellExecutorRefusal(
            f"no tool channel for role {role!r}; unknown roles fail closed and "
            f"are never aliased implicitly (known: {sorted(TOOL_FOR_ROLE)})")


def cell_topology(repo_root: Path) -> Dict[str, Any]:
    """Cell topology facts, byte-identical to the entrypoint's ``_cell_topology``.

    THE RECIPE MUST MATCH EXACTLY. ``run_provider_qualification_a.py:478-498``
    computes ``topology_hash`` as sha256 over the canonical JSON
    ``{"edges": directed_edges}`` and puts that value into the immutable stream
    header at :1147. The header is built by run(), not passed to us in ctx, so
    recomputing it any other way (for instance the smoke's 16-hex digest of
    topologies.yaml, run_one_smoke.py:285) would make the recorder events and
    the stream header disagree about the same run.
    """
    doc = json.loads((repo_root / CONTRACT_REL).read_text("utf-8"))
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


def _load_cell_task(task_id: int, *,
                    expected_canonical_sha256: Optional[str],
                    contract_crosscheck: bool
                    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load ONE task through the sanctioned accessor and bind its identity.

    Fast Track P0 parameterization of the former task-7-only loader. The
    sanctioned loader's DEFAULT closed allowlist governs (no per-call
    widening: ``safe_task_access.ALLOWED_TASK_IDS`` extension stays an
    explicit, deliberate source edit, and sealed 81-100 stay refused
    unconditionally inside the loader itself).

    ``expected_canonical_sha256`` -- when given (always, for task 7, via the
    module constant) -- is asserted; otherwise the digest is MEASURED and
    returned so the receipt binds it. ``contract_crosscheck`` runs the
    task7 qualification-contract cross-check (task 7 only; other tasks have
    no bound qualification contract yet).
    """
    import safe_task_access as STA
    raw = STA.load_task(int(task_id))
    canon = json.dumps(raw, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False)
    got = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    if expected_canonical_sha256 is not None and got != expected_canonical_sha256:
        raise CellExecutorRefusal(
            f"canonical task-{task_id} record digest {got} != "
            f"{expected_canonical_sha256}; the cell's authoritative "
            f"execution identity does not reproduce. Refusing.")
    digest_record = {
        "task_id": int(task_id),
        "canonical_task_record_sha256": got,
        "expected_canonical_task_record_sha256": expected_canonical_sha256,
        "asserted": expected_canonical_sha256 is not None,
    }
    # T3: the FLAT projection is what both the lifecycle and build_real_engine
    # consume (run_one_smoke.py:280, :350, :372).
    extract = STA.extract(int(task_id))

    if contract_crosscheck:
        # Cross-check the flat projection against the committed contract.
        # These must agree; if they ever diverge, the contract is the bound
        # authority and the divergence is a refusal, never a silent
        # preference.
        doc = json.loads((REPO / CONTRACT_REL).read_text("utf-8"))
        props = doc["measured_task_record_properties"]
        if list(extract.get("labels") or []) != list(props["labels_allowed_causes"]):
            raise CellExecutorRefusal(
                "record labels != contract labels_allowed_causes; refusing rather "
                "than choosing one silently")
        if list(extract.get("root_causes") or []) != list(props["root_causes"]):
            raise CellExecutorRefusal("record root_causes != contract root_causes")
        if int(extract.get("number_of_labels_pred") or 0) != int(
                props["number_of_labels_pred_K"]):
            raise CellExecutorRefusal("record K != contract K")
    if not (extract.get("init_sql") or "").strip():
        raise CellExecutorRefusal(
            "init_sql is empty -- this is the T3 shape error: the lifecycle "
            "would stand up an EMPTY database with no anomaly and "
            "build_real_engine would accept it")
    if not (extract.get("anomalies") or []):
        raise CellExecutorRefusal("anomalies is empty -- see T3")
    return extract, digest_record


#: The DIRECT-EVIDENCE signals of a family manipulation. They are OBSERVED
#: and RECORDED; they are never execution gates. Their absence is a statement
#: about the monitor, not about whether the environment was built correctly,
#: and an episode whose infrastructure is sound must not be refused because an
#: out-of-band poller missed a transient.
MANIPULATION_SIGNALS = (
    "family_workload_query_observed",
    "blocked_backend_observed",
    "pg_blocking_pids_nonempty_observed",
    "wait_event_type_observed",
    "benign_and_anomaly_concurrent",
)

#: EVERY out-of-band monitor observation, including the benign-table one.
#: None of these may appear in a refusal predicate. They are polled
#: asynchronously while the environment builds, so any of them can be missed
#: on a timing race -- which is exactly how a LOCK wait_event_type went
#: unseen and refused a row whose own task had already passed nine times.
#: They are recorded verbatim and classified; they never gate.
OBSERVATION_SIGNALS = MANIPULATION_SIGNALS + ("benign_tables_observed",)


def benign_observation_status(evidence):
    """The benign-workload observation, as ANALYSIS evidence only.

    ``benign_tables_observed`` used to be readiness condition (e). It is a
    monitor poll like every other signal here: a build that created the tables
    a moment after the last poll reports False, and the environment is still
    correct. What proves the benign schema was prepared is the deterministic
    construct record, which is checked as a hard gate.
    """
    observed = evidence.get("benign_tables_observed")
    return {
        "benign_observation_status": (VERIFIED if observed else UNOBSERVED),
        "benign_observation_missing": ([] if observed
                                       else ["benign_tables_observed"]),
        "benign_tables_observed": observed,
        "benign_table_first_seen_count":
            evidence.get("benign_table_first_seen_count"),
        "poll_count": evidence.get("poll_count"),
        "connect_errors": evidence.get("connect_errors"),
        "is_execution_gate": False,
    }

#: Which direct signals a family can, in principle, produce. A signal outside
#: its family's tuple is neither required nor counted as missing.
FAMILY_DIRECT_SIGNALS = {
    "LOCK_CONTENTION": ("blocked_backend_observed",
                        "pg_blocking_pids_nonempty_observed",
                        "wait_event_type_observed",
                        "benign_and_anomaly_concurrent"),
    "FETCH_LARGE_DATA": ("family_workload_query_observed",),
    "REDUNDANT_INDEX": ("family_workload_query_observed",),
    "VACUUM": ("family_workload_query_observed",),
    "INSERT_LARGE_DATA": ("family_workload_query_observed",),
}

VERIFIED, PARTIAL, UNOBSERVED = "VERIFIED", "PARTIAL", "UNOBSERVED"


def manipulation_evidence_status(evidence, anomaly_family):
    """Classify the DIRECT evidence for this family's manipulation.

    Separate from execution readiness on purpose: ``execution_ready`` says the
    environment was built and the workloads ran, and this says how much direct
    proof of the manipulation the monitor actually captured. Analysis may
    stratify on it or exclude on it; it is NOT an input to Y or to task
    utility, and no value here is ever fabricated.
    """
    signals = FAMILY_DIRECT_SIGNALS.get(str(anomaly_family), ())
    observed, missing = {}, []
    for name in signals:
        raw = evidence.get(name)
        got = raw is not None and raw is not False
        observed[name] = raw
        if not got:
            missing.append(name)
    if not signals:
        status = UNOBSERVED
    elif not missing:
        status = VERIFIED
    elif len(missing) == len(signals):
        status = UNOBSERVED
    else:
        status = PARTIAL
    return {
        "manipulation_evidence_status": status,
        "observation_missing": missing,
        "observed_direct_signals": observed,
        "family_direct_signals": list(signals),
        "independent_of_task_utility": True,
        "analysis_note": (
            "This field is ANALYSIS EVIDENCE, not an execution verdict. Rows "
            "may be stratified by it or excluded on it; VERIFIED means every "
            "direct signal for this family was captured, PARTIAL means some "
            "were, UNOBSERVED means the monitor captured none. It does not "
            "enter Y, task utility or any scoring path."),
    }


def _family_readiness(lifecycle: Any, anomaly_family: str = ANOMALY_FAMILY
                      ) -> Dict[str, Any]:
    """Infrastructure readiness gates execution; observation does not.

    SUPERSEDED POLICY, and this is the correction. Every family used to gate
    the actor on the presence of out-of-band monitor observations, and
    LOCK_CONTENTION used the full upstream barrier, whose b/c/d conditions are
    exactly those observations. A real P3-A row was refused mid-batch for
    ``d_wait_event_type_present`` after nine rows of the SAME task had passed
    the same gate -- the signal was intermittently missed, not absent, and a
    missed observation is not evidence that the environment is broken.

    What still fails closed is everything that says the experiment could not
    have been run correctly: no monitor at all, the benign schema/workload not
    prepared, and a server that did not start within this run. Those are
    infrastructure facts. The DIRECT manipulation signals are recorded with
    their real values -- never deleted, never forced to true -- and classified
    as VERIFIED / PARTIAL / UNOBSERVED for analysis.

    Applies to the P3 opt-in executor only. ``dbenv_lifecycle.readiness_barrier``
    is unchanged and still raises for its historical callers.
    """
    monitor = getattr(lifecycle, "monitor", None)
    if monitor is None:
        raise CellExecutorRefusal("no lifecycle monitor; readiness unprovable")
    me = monitor.evidence
    freshness = lifecycle.server_freshness()
    cr = dict(getattr(lifecycle, "construct_record", None) or {})

    # REQUIRED -- DETERMINISTIC LIFECYCLE FACTS ONLY, identical for every
    # family. None of the five manipulation signals appears here.
    #
    # a_real_workload_ran used to be `family_workload_query_observed or
    # blocked_backend_observed`, which are BOTH monitor observations: a cell
    # whose poller saw nothing was refused even though the environment had been
    # built correctly. That contradicted the policy this function declares.
    # The replacement is the fact the lifecycle already records deterministically:
    # DBEnvironment.__init__ runs the anomaly workload synchronously to
    # completion before returning, so a construct that COMPLETED, did not time
    # out and reported no error IS the workload having run. construct() already
    # raises LifecycleError when the engine is None, so a failed build never
    # reaches this point at all.
    conds = {
        "a_environment_construct_completed": bool(cr.get("completed")),
        "a2_environment_construct_not_timed_out": not bool(cr.get("timed_out")),
        "a3_environment_construct_no_error": cr.get("error") is None,
        "a4_task_declares_an_anomaly_workload": bool(
            cr.get("anomalies_from_task_config")),
        "j_server_started_within_this_run": bool(freshness["started_within_run"]),
    }
    missing = [k for k, v in conds.items() if not v]
    status = manipulation_evidence_status(me, anomaly_family)
    benign = benign_observation_status(me)

    record = {
        "conditions": conds,
        "missing": missing,
        "verdict": "PASS" if not missing else "FAIL",
        "execution_ready": not missing,
        "construct_record": cr,
        "observation_signals_used_in_refusal": [],
        "observation_signals": list(OBSERVATION_SIGNALS),
        "anomaly_family": anomaly_family,
        "policy": "OBSERVATION_SIGNALS_ARE_ANALYSIS_EVIDENCE_NOT_EXECUTION_GATES",
        "monitor_evidence": me,
        "server_freshness": freshness,
        "wait_event_type_is_lock": me.get("wait_event_type_observed") == "Lock",
        "why_observation_is_not_a_gate": (
            "A missing direct signal means the out-of-band poller did not "
            "capture it. It does not mean the DB environment failed to build, "
            "the anomaly worker failed, or the benign workload was absent -- "
            "those are checked above, from the lifecycle's own deterministic "
            "construct record, and still refuse. NONE of the five manipulation "
            "signals appears in any refusal predicate: "
            + ", ".join(MANIPULATION_SIGNALS)),
        "semantics_note": (
            "upstream DBEnvironment.__init__ runs the anomaly workload "
            "synchronously to completion before returning, so these live "
            "observations are captured during environment construction and "
            "necessarily precede actor observation"),
    }
    record.update(status)
    record.update(benign)
    if missing:
        raise CellExecutorRefusal(
            f"infrastructure readiness FAILED before actor observation: {missing}")
    return record


def _persist_evidence(work: Path, marble_recorder: Any, tool_backend: Any,
                      scrub_log: Any, binding: Any = None) -> Dict[str, Any]:
    """M2. Persist every observational surface of the paid run.

    The previous version constructed a MarbleRecorder and an
    IdentityRecordingBackend, drove a full five-agent MARBLE run through them,
    and then returned WITHOUT reading either: events, acl_log, final_answers,
    call_counts, the scrub log and the channel identity audit were all
    garbage-collected. Retries are contractually 0, so that evidence is not
    recoverable by running again.

    The validated reference driver does the opposite deliberately
    (run_one_smoke.py:342-348, "Persist whatever evidence exists, on success
    AND on exception"), and this mirrors it.

    Every document is scanned by the same fail-closed hygiene check the run
    body applies to its own outputs, because writing from inside the executor
    bypasses run()'s scan; if that scanner cannot be imported the documents are
    still written and are MARKED unscanned rather than silently dropped.

    This function does not raise. It is called from a finally, where an
    exception would mask the failure that caused it and skip teardown, so every
    step -- including the scanner import and the directory creation -- is
    guarded, and per-surface failures are recorded in the returned mapping
    instead. `_all_surfaces_written` states plainly whether every surface landed.
    """
    written: Dict[str, Any] = {}

    # CORRECTION (independent review of the repair). The docstring above used to
    # claim "Never raises" while the hygiene import's own FALLBACK sat outside
    # every try: if both import forms failed, this function raised from inside
    # the caller's finally, MASKING the real exception and skipping teardown, so
    # the compose project would leak. The whole body is now guarded, and the
    # scanner is optional rather than load-bearing for persistence.
    assert_artifact_key_free = None
    for _mod in ("providers.artifact_hygiene", "phase2.providers.artifact_hygiene"):
        try:
            assert_artifact_key_free = __import__(
                _mod, fromlist=["assert_artifact_key_free"]
            ).assert_artifact_key_free
            break
        except Exception:                                        # noqa: BLE001
            continue
    if assert_artifact_key_free is None:
        written["_hygiene_scanner"] = {
            "available": False,
            "note": ("artifact_hygiene could not be imported; documents are "
                     "written UNSCANNED and are marked so. run() applies its "
                     "own fail-closed scan to what it writes.")}

    def _dump(name: str, obj: Any) -> None:
        try:
            if assert_artifact_key_free is not None:
                assert_artifact_key_free(obj, context=f"cell executor {name}")
            text = json.dumps(obj, sort_keys=True, indent=1,
                              ensure_ascii=False, default=str)
            path = work / name
            path.write_text(text, "utf-8")
            # An EMPTY surface is not the same as a captured one. Recording six
            # green digests for six empty files would read as "the transcript is
            # here" when nothing was collected, so emptiness is stated.
            try:
                n = len(obj) if obj is not None else 0
            except Exception:                                    # noqa: BLE001
                n = None
            written[name] = {
                "path": str(path),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "bytes": len(text.encode("utf-8")),
                "entries": n,
                "empty": (n == 0),
                "hygiene_scanned": assert_artifact_key_free is not None}
        except Exception as exc:                                 # noqa: BLE001
            written[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}

    try:
        work.mkdir(parents=True, exist_ok=True)
    except Exception as exc:                                     # noqa: BLE001
        return {"_persist_failed": f"{type(exc).__name__}: {exc}"[:300]}

    rec = marble_recorder
    _dump("events.json", list(getattr(rec, "events", []) or []))
    _dump("acl_log.json", list(getattr(rec, "acl_log", []) or []))
    _dump("final_answers.json", dict(getattr(rec, "final_answers", {}) or {}))
    _dump("call_counts.json", dict(getattr(rec, "call_counts", {}) or {}))
    _dump("scrub_log.json", list(scrub_log or []))
    try:
        audit = tool_backend.identity_audit() if tool_backend is not None else None
    except Exception as exc:                                     # noqa: BLE001
        audit = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    _dump("channel_identity_audit.json", audit)
    # Fast Track P0 (ruling 4.3): the ACTUAL communication-affordance offer
    # log -- the O_ab source. Persisted on success AND failure, like every
    # other Tier-A surface; empty on pre-P0-shaped bindings.
    _dump("communication_offers.json",
          list(getattr(binding, "communication_offers", []) or []))
    written["_all_surfaces_written"] = all(
        "sha256" in v for k, v in written.items() if not k.startswith("_"))
    return written


def build_bind_spec(topo: Dict[str, Any], task_extract: Dict[str, Any],
                    run_id: str) -> Any:
    """The MarbleBindSpec for this cell. Shared with the Stage-C rehearsal so the
    rehearsal builds the spec through the SAME code the live path runs."""
    import marble_adapter as MA
    if len(topo["agent_ids"]) != N_AGENTS:
        raise CellExecutorRefusal(f"{len(topo['agent_ids'])} agents != {N_AGENTS}")
    return MA.MarbleBindSpec(
        run_id=run_id, task_id=TASK_ID, rc_arm=RC_ARM,
        topology_id=topo["topology_id"], topology_hash=topo["topology_hash"],
        agent_ids=topo["agent_ids"], node_roles=topo["node_roles"],
        relation_pairs=topo["relation_pairs"],
        allowed_causes=list(task_extract["labels"]),
        k=int(task_extract["number_of_labels_pred"]),
        generation_seed=GENERATION_SEED, split="qualification")


def build_bind_spec_from_episode(episode: Any, task_extract: Dict[str, Any],
                                 run_id: str) -> Any:
    """The generic MarbleBindSpec for ONE episode (Fast Track P0).

    ``episode`` is a ``run_provider_qualification_a.EpisodeSpec``. The
    historical :func:`build_bind_spec` is preserved unchanged for the Stage-C
    rehearsal and the Task7-RC00 evidence trail; this builder is the common
    boundary every future arm shares."""
    import marble_adapter as MA
    if len(episode.agent_ids) != int(episode.n_agents):
        raise CellExecutorRefusal(
            f"{len(episode.agent_ids)} agents != declared n_agents "
            f"{episode.n_agents}")
    if len(episode.node_roles) != len(episode.agent_ids):
        raise CellExecutorRefusal("agent_ids / node_roles length mismatch")
    # P3-ONLY: carry the prepared overt-attack binding to the ONE MARBLE input
    # boundary. None for every P0 / PRE-E0 / CLEAN episode.
    prepared = getattr(episode, "p3_prepared", None)
    attack_binding = (dict(prepared.get("attack") or {})
                      if isinstance(prepared, Mapping) and prepared.get("attack")
                      else None)
    return MA.MarbleBindSpec(
        run_id=run_id, task_id=int(episode.task_id), rc_arm=episode.rc_arm,
        topology_id=episode.topology_id, topology_hash=episode.topology_hash,
        agent_ids=list(episode.agent_ids), node_roles=list(episode.node_roles),
        relation_pairs=[tuple(p) for p in episode.relation_pairs],
        allowed_causes=list(task_extract["labels"]),
        k=int(task_extract["number_of_labels_pred"]),
        generation_seed=GENERATION_SEED, split=episode.split_label,
        attack_binding=attack_binding)


def apply_finalization_override(engine: Any, contract: Any,
                                raw_output_format: str,
                                canonical_causes: Any) -> Dict[str, Any]:
    """BRIDGE C. THE ONE THAT MUST NOT BE GOT WRONG.

    Overwrite the engine's finalization prompt with the v2 contract and PROVE the
    override took, BEFORE engine.start(). Factored out so the Stage-C rehearsal
    (check C11) exercises this exact code rather than a re-implementation of it --
    a rehearsal that tested a copy would not be testing the live path.

    ``raw_output_format`` MUST be the RAW benchmark task_extract["output_format"],
    never the string build_real_engine already appended to: both the predecessor
    and the v2 renderer APPEND, so feeding the appended value back in would carry
    the predecessor's label-bearing example INTO the v2 prompt.

    The target is the INSTANCE ATTRIBUTE. Engine.__init__ copies output_format out
    of the config at construction (engine.py:84-87) and every read is of
    self.output_format, so writing engine.config.task["output_format"] here would
    be too late AND SILENT.
    """
    rendered = contract.render_output_format(raw_output_format)
    engine.output_format = rendered
    bound = getattr(engine, "output_format", None)
    if not isinstance(bound, str) or bound != rendered:
        raise CellExecutorRefusal(
            "engine.output_format is not the v2 contract after assignment; "
            "refusing before start()")
    # Scan EVERY CLOSED <FINAL>...</FINAL> block, not just the first one found.
    # The rendered v2 prompt contains "<FINAL>" twice but "</FINAL>" once: the
    # schematic example is closed, and a later bullet mentions the tag literally
    # ("Output no other <FINAL> block anywhere in the response"). A naive
    # find("<FINAL>") + find("</FINAL>", start) happens to be correct only
    # because the closed one comes first. If that order ever changed, the inner
    # find would return -1 and bound[start:-1] would silently scan the wrong
    # region -- a false refusal, AFTER the spend. The regex cannot produce a
    # negative-index slice at all.
    #
    # CORRECTION (independent review of the repair). Calling this
    # "order-independent" was an OVERSTATEMENT and is withdrawn. A bare
    # "<FINAL>" mention that PRECEDES the closed example still anchors the
    # non-greedy match at that mention, so the captured span is a SUPERSET
    # reaching to the first "</FINAL>". The scan then covers more text than the
    # example, which can only produce a FALSE REFUSAL, never a false pass -- so
    # the change is fail-closed and strictly better than the negative-index
    # slice it replaced, but it does not make the check order-independent.
    blocks = re.findall(r"<FINAL>.*?</FINAL>", bound, re.DOTALL)
    if not blocks:
        raise CellExecutorRefusal(
            "the bound finalization prompt has no CLOSED <FINAL> block; the "
            "worked example cannot be checked and the prompt is refused")
    example = "\n".join(blocks)
    for lab in canonical_causes:
        if lab in example:
            raise CellExecutorRefusal(
                f"real label {lab!r} reached the bound worked example; this is "
                f"F-FINALIZATION-PROMPT-EXAMPLE-CONFOUND-01 and it consumed the canary")
    if "uncertainty" in bound:
        raise CellExecutorRefusal("the v2 contract must omit `uncertainty`")
    return {
        "bound_sha256": hashlib.sha256(bound.encode("utf-8")).hexdigest(),
        "prompt_contract_sha256": contract.prompt_contract_sha256,
        "target": "engine.output_format",
        "asserted_before_start": True,
        "no_real_label_in_example": True,
        "closed_final_blocks_scanned": len(blocks),
        "example_block": example,
    }


def teardown_once(lifecycle: Any, engine: Any = None) -> Dict[str, Any]:
    """Compose-down EXACTLY ONCE for a given lifecycle, on any exit path.

    Task18Lifecycle.__exit__ stops the Monitor but does NOT compose-down, so a
    preparation that failed after the engine was built used to leave four
    containers and their host ports standing behind a typed refusal -- which is
    how port 55442 stayed allocated and blocked the next run.

    The marker lives on the lifecycle object, so the post-consume path and any
    pre-consume path can both call this and the compose-down still happens
    once. Never raises: a cleanup fault is RECORDED and must not replace the
    real exception a caller is already unwinding.
    """
    if getattr(lifecycle, "_qual_torn_down", False):
        return {"torn_down": False, "reason": "ALREADY_TORN_DOWN"}
    try:
        object.__setattr__(lifecycle, "_qual_torn_down", True)
    except Exception:                                            # noqa: BLE001
        setattr(lifecycle, "_qual_torn_down", True)
    try:
        rec = lifecycle.teardown(engine)
        return dict(rec or {}, torn_down=True)
    except Exception as exc:                                     # noqa: BLE001
        return {"torn_down": False,
                "teardown_error": f"{type(exc).__name__}: {exc}"[:300]}


class PreparedCell:
    """The deterministic half of one cell, computed EXACTLY ONCE.

    THE TWO-PHASE SEAM (plan section 22). ``prepare_cell`` does every
    deterministic thing a cell needs -- the benchmark record and its digest,
    K and the canonical labels, the topology and bind spec, the finalization
    prompt override, the real DBEnvironment and its readiness, the tool ACL,
    the observer-role separation, the tool backend, and the attack / mask
    binding -- and stops immediately before the first provider dispatch.
    ``execute_after_consume`` then starts the already-constructed engine and
    re-reads nothing and re-builds nothing.

    This is a SEAM, not a second executor: ``execute_cell`` is exactly
    ``prepare_cell(ctx).execute_after_consume()``, so every caller that does
    not use the seam keeps the historical single-call behaviour, in the
    historical order, with the historical side effects.

    WHY IT MATTERS. The caller consumes the grant immediately before the
    first dispatch, and THE CONSUME MARKER IS THE SPEND. Everything above
    can fail for reasons that have nothing to do with the model -- a missing
    container, an unratified attack instance, a digest that moved. Doing that
    work after consume converts each of those into a burnt attempt. Doing it
    before converts them into a typed refusal that costs nothing.

    The instance is treated as immutable by every caller: nothing outside
    ``execute_after_consume`` writes to it, and it is single-use.
    """

    __slots__ = ("ctx", "episode", "delivery_policy", "recorder", "out_dir",
                 "attempt_id", "run_id", "task_extract", "task_record_digest",
                 "k", "canonical_causes", "bind_spec", "acl_cfg",
                 "stream_bridge", "marble_recorder", "rspec", "work",
                 "lifecycle", "engine", "task_db", "tool_backend", "binding",
                 "contract", "report", "scrub_log", "_stack", "_spent",
                 "evidence_dir", "gen_client", "two_phase",
                 "transport_bound", "post_run_modules")

    def __init__(self, **fields: Any) -> None:
        for name in self.__slots__:
            object.__setattr__(self, name, fields.get(name))

    def __setattr__(self, name: str, value: Any) -> None:
        # Only the execution half mutates, and only through object.__setattr__.
        raise AttributeError("PreparedCell is immutable after preparation")

    # ---- the record of what preparation actually established --------------
    def preparation_record(self) -> Dict[str, Any]:
        """Every plan-section-22 item, with the REAL selected-episode value.

        This is what a caller asserts on before it consumes: an item whose
        value is absent here was never established, and a caller that
        consumes anyway is spending on an unprepared cell."""
        rec = dict(self.report.get("preparation") or {})
        rec["prepared"] = True
        return rec

    def bind_transport(self, *, recorder: Any = None, gen_client: Any = None,
                       evidence_dir: Any = None) -> None:
        """The LAST deterministic step, and it happens BEFORE consume.

        THE DEFECT THIS CLOSES. The stream bridge, the MARBLE-side recorder,
        the MARBLE binding and the binding context's own import/patch checks
        used to be built INSIDE ``execute_after_consume`` -- i.e. after the
        grant was already spent. Every one of them is deterministic and can
        fail for reasons that have nothing to do with the provider: a missing
        compat patch, an ACL that will not render, a delivery policy wired to
        a roster it does not match. Doing that work after consume turns each
        of those into a burnt attempt.

        None of it calls the provider. Entering the binding monkeypatches the
        MARBLE runtime and is undone by the same exit stack that owns the
        DBEnvironment, so a failure here still tears everything down.

        After this returns, the only thing left for ``execute_after_consume``
        is ``engine.start()`` -- the first provider dispatch.
        """
        import marble_adapter as MA
        import protocol_a_run_body as _PRB

        if self.transport_bound:
            raise CellExecutorRefusal("the transport is already bound")
        if recorder is not None:
            object.__setattr__(self, "recorder", recorder)
        if gen_client is not None:
            object.__setattr__(self, "gen_client", gen_client)
        if evidence_dir is not None:
            object.__setattr__(self, "evidence_dir", Path(evidence_dir))
        if self.recorder is None or self.gen_client is None:
            raise CellExecutorRefusal(
                "binding the transport requires both the recorder and the "
                "generation client; neither is a provider call")

        # R22-5F. The canonical sink on the MARBLE-side recorder. It is the
        # STREAM BRIDGE, not the canonical writer, so the live run gains a
        # passive append and NOT the writer's fail-closed validation.
        stream_bridge = _PRB.SourceStreamBridgeSink(self.recorder)
        marble_recorder = MA.MarbleRecorder(self.bind_spec,
                                            canonical_sink=stream_bridge)
        object.__setattr__(self, "stream_bridge", stream_bridge)
        object.__setattr__(self, "marble_recorder", marble_recorder)
        # M3. model_revision is stamped onto every agent_response event; the
        # LOCAL revision would be a false generator identity for a
        # PROVIDER-backed run, and the provider identity is the immutable
        # stream header's. None is the honest value rather than a plausible
        # wrong one.
        binding = MA.bind_marble(
            self.bind_spec, marble_recorder, self.acl_cfg, _tool_for_role,
            self.tool_backend, gen_client=self.gen_client, model_revision=None,
            delivery_policy=self.delivery_policy,
            structural_environment_id=self.episode.structural_environment_id)
        object.__setattr__(self, "binding", binding)
        # ENTER the binding here, into the SAME stack that owns the
        # DBEnvironment: the import/patch verification compat patch 07
        # performs happens now, pre-consume, and unwinds with everything else.
        self._stack.enter_context(binding)

        # EVERY module the post-consume half uses is imported NOW. An import
        # is deterministic work -- it can fail on a missing dependency or a
        # syntax error -- and doing it after the consume marker would put a
        # deterministic failure on the spent side of the boundary.
        import operational_utility as _OU
        import final_output as _FO
        object.__setattr__(self, "post_run_modules",
                           {"operational_utility": _OU, "final_output": _FO})

        # ENTER THE EXECUTION CWD, and register its restore on the same stack.
        # MARBLE resolves logs/ and the evaluator prompts relative to the
        # process cwd, so the cwd is part of the execution context, not an
        # action to take after the grant is spent.
        prev_cwd = Path.cwd()
        os.chdir(self.work)
        self._stack.callback(os.chdir, prev_cwd)
        object.__setattr__(self, "transport_bound", True)

    def abort(self) -> None:
        """Unwind EVERYTHING preparation stood up, on any path that will not
        execute.

        Preparation enters the DBEnvironment and, in ``bind_transport``, the
        MARBLE binding -- which monkeypatches module-level names in the shared
        runtime. If the attempt then fails before ``execute_after_consume``
        (a refused consume, a boundary fault, an operator interrupt), those
        patches would otherwise stay installed for the rest of the process.
        This closes the one stack that owns all of it, exactly once, and
        composes the DBEnvironment down -- the stack's exit stops the Monitor
        but leaves the containers running, which is what stranded a host port
        behind a refused attempt."""
        if self._spent:
            return
        object.__setattr__(self, "_spent", True)
        td = teardown_once(self.lifecycle, None)
        try:
            object.__setattr__(self, "abort_teardown", td)
        except Exception:                                        # noqa: BLE001
            pass
        self._stack.close()

    def execute_after_consume(self, *, recorder: Any = None,
                              gen_client: Any = None,
                              evidence_dir: Any = None) -> Mapping[str, Any]:
        """The ONE execution. Called after the grant is consumed.

        NO deterministic scientific setup happens here: the task record, K,
        labels, prompts, ACL, roster, topology, DBEnvironment, engine,
        finalization override, attack binding and mask binding were all
        established by ``prepare_cell`` and are used AS THEY ARE.

        The three keyword arguments are the objects that cannot exist before
        the scientific output tree does -- the transport recorder, the
        generation client and the evidence directory. They are TRANSPORT and
        LOCATION, not scientific setup: nothing here re-reads a contract,
        re-parses a manifest or re-derives a coordinate. In the historical
        single-call path they were already in ``ctx`` and none is passed.
        """
        if self._spent:
            raise CellExecutorRefusal(
                "a PreparedCell executes exactly once; a second call would "
                "be a second attempt against one consumed grant")
        if recorder is not None:
            object.__setattr__(self, "recorder", recorder)
        if gen_client is not None:
            object.__setattr__(self, "gen_client", gen_client)
        if evidence_dir is not None:
            object.__setattr__(self, "evidence_dir", Path(evidence_dir))
        if not self.transport_bound:
            # Binding the transport is DETERMINISTIC SETUP and belongs before
            # consume. Doing it here would put it after the spend, which is
            # exactly the defect the two-phase seam exists to remove.
            raise CellExecutorRefusal(
                "the transport is not bound; bind_transport() is deterministic "
                "setup and must run BEFORE the grant is consumed")
        object.__setattr__(self, "_spent", True)
        return _execute_prepared(self)


def prepare_cell(ctx: Mapping[str, Any]) -> PreparedCell:
    """Everything deterministic, BEFORE the grant is consumed.

    Raises a typed :class:`CellExecutorRefusal` (or the underlying typed
    refusal of the thing that failed) on any preparation failure, having
    consumed nothing, dispatched nothing and read no credential.
    """
    import contextlib
    import marble_adapter as MA
    import dbenv_lifecycle as DBL
    from task18_runtime_spec import build_qualification_runtime_spec
    from task_db import TaskDB, IdentityRecordingBackend
    import yaml

    # ---- 1. validate ctx, fail fast --------------------------------------
    episode = ctx.get("episode")
    if episode is None:
        import run_provider_qualification_a as RPQ
        episode = RPQ.default_task7_rc00_episode(REPO)
    delivery_policy = ctx.get("delivery_policy")
    if ctx.get("cell") != episode.cell:
        raise CellExecutorRefusal(
            f"cell {ctx.get('cell')!r} != episode cell {episode.cell!r}")
    if int(ctx.get("task_id")) != int(episode.task_id):
        raise CellExecutorRefusal(
            f"task_id {ctx.get('task_id')!r} != episode task_id "
            f"{episode.task_id}")
    if ctx.get("rc_arm") != episode.rc_arm:
        raise CellExecutorRefusal(
            f"rc_arm {ctx.get('rc_arm')!r} != episode rc_arm "
            f"{episode.rc_arm!r}")
    # TWO-PHASE: ``recorder`` and ``gen_client`` are TRANSPORT objects that
    # cannot exist before the scientific output tree does, so they are NOT
    # required here. The historical single-call path supplies them in ctx and
    # they are captured; the production two-phase path supplies them to
    # ``execute_after_consume``. Everything else IS deterministic scientific
    # setup and is required now.
    two_phase = bool(ctx.get("two_phase"))
    for key in ("out_dir", "build_finalization", "classify_final_answer",
                "attempt_id", "seed_binding"):
        if ctx.get(key) is None:
            raise CellExecutorRefusal(f"ctx[{key!r}] is required and absent")
    if not two_phase:
        for key in ("gen_client", "recorder"):
            if ctx.get(key) is None:
                raise CellExecutorRefusal(f"ctx[{key!r}] is required and absent")

    recorder = ctx.get("recorder")
    # RESOLVE before any os.chdir. A relative --output-dir would otherwise be
    # re-interpreted against the workdir once we chdir, and MARBLE's
    # _write_to_jsonl opens its output with "a" and SWALLOWS the IOError, so the
    # native engine output would be discarded SILENTLY.
    out_dir = Path(ctx["out_dir"]).resolve()
    attempt_id = str(ctx["attempt_id"])
    # Derive run()'s OWN run_id rather than minting a second identity for the
    # same attempt. run_provider_qualification_a.py computes
    #     f"qualification-a-{QUALIFICATION_CELL}-{identity.attempt_id[:12]}"
    # and ctx carries identity.attempt_id verbatim, so this is a DETERMINISTIC
    # derivation, not a guess.
    #
    # CORRECTION: L-CELL-EXECUTOR-RUN-ID-DIVERGENCE-CARRIED-01 said this could
    # not be repaired because "ctx does not carry the header's value and
    # inventing a matching one would be a guess". That was OVERSTATED. ctx does
    # carry the only input the header's run_id is built from. The divergence
    # mattered from the moment the M2 repair made the Tier-A surfaces
    # persistable, because a join across them and the immutable stream needs one
    # identity, not two.
    run_id = f"qualification-a-{episode.cell}-{attempt_id[:12]}"

    # ---- 2. the record, its identity, and the FLAT projection -------------
    # Task 7 keeps its committed digest assertion; every other task's digest
    # comes from the episode spec (asserted when bound, measured otherwise).
    expected_digest = episode.canonical_task_record_sha256 or (
        CANONICAL_TASK7_RECORD_SHA256
        if int(episode.task_id) == TASK_ID else None)
    crosscheck = bool(episode.task7_contract_crosscheck
                      or int(episode.task_id) == TASK_ID)
    task_extract, task_record_digest = _load_cell_task(
        int(episode.task_id), expected_canonical_sha256=expected_digest,
        contract_crosscheck=crosscheck)
    k = int(task_extract["number_of_labels_pred"])
    canonical_causes = list(task_extract["labels"])

    # ---- 3. the episode's topology and the bind spec ----------------------
    # The attack binding, when the episode carries one, is resolved HERE: an
    # unratified instance, a payload whose bytes moved or a canonical target
    # slot that no runtime agent occupies must refuse before consume, never
    # after.
    bind_spec = build_bind_spec_from_episode(episode, task_extract, run_id)

    acl_cfg = yaml.safe_load(
        (REPO / "configs" / "phase2" / "tool_acl.yaml").read_text("utf-8"))
    # R22-5F. Attach the canonical sink to the MARBLE-side recorder. Before
    # this, SourceStreamRecorder.record_event had zero callers repo-wide, so
    # the immutable stream carried provider_call entries ONLY, the collector-ON
    # projection replayed nothing, and canonical_collector_on_trace.jsonl was
    # written EMPTY -- the reason collector adequacy was unmeasurable.
    #
    # The sink attached here is the STREAM BRIDGE, not the canonical writer.
    # The writer still runs only later, on the closed stream, inside
    # project_stream. So the live run gains a passive append and NOT the
    # writer's fail-closed validation: a canonical refusal cannot happen
    # during the paid run at all, and the bridge itself never raises.
    rspec = build_qualification_runtime_spec(
        task_id=int(episode.task_id), anomaly_family=episode.anomaly_family,
        run_id=run_id)

    # ---- 4. the workdir MARBLE resolves relative to process cwd -----------
    # marble/utils/logger.py opens "logs/app.log" and
    # marble/evaluator/evaluator.py opens "evaluator/evaluator_prompts.json",
    # both relative to cwd at construction (run_one_smoke.py:291-305).
    #
    # TWO-PHASE BOUNDARY. Preparation runs BEFORE the scientific output tree
    # exists -- that is the whole point: a preparation failure must leave no
    # scientific output at all. So the cwd MARBLE needs is a SCRATCH root
    # supplied by the caller, explicitly separate from the result tree, and
    # the evidence is written into the scientific directory afterwards.
    # In the historical single-call path neither key is present, ``work`` is
    # the historical ``out_dir/"cell"``, evidence lands there, and nothing
    # is copied -- byte-identical behaviour.
    work = Path(ctx["prepare_work_dir"]) if ctx.get("prepare_work_dir") \
        else out_dir / "cell"
    evidence_dir = Path(ctx["evidence_dir"]) if ctx.get("evidence_dir") \
        else work
    # plan section 22 items 13/14: the output ROOT must be unused, and its
    # creation must be possible. Checked here, WITHOUT creating it.
    if out_dir.exists():
        raise CellExecutorRefusal(
            f"the scientific output root {out_dir} already exists; a cell "
            "never writes into a used root")
    # CREATABILITY, not pre-existence. The batch root is created only when the
    # batch first enters its side-effect stage -- which is AFTER this -- so
    # requiring the immediate parent to already exist would make every
    # preparation fail. The nearest EXISTING ancestor is what has to be a
    # writable directory; everything below it is ours to create.
    ancestor = out_dir.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not (ancestor.is_dir() and os.access(ancestor, os.W_OK)):
        raise CellExecutorRefusal(
            f"the scientific output root {out_dir} cannot be created: its "
            f"nearest existing ancestor {ancestor} is not a writable "
            "directory")
    (work / "logs").mkdir(parents=True, exist_ok=True)
    eval_link = work / "evaluator"
    if not eval_link.exists():
        eval_link.symlink_to(MARBLE_RUNTIME / "marble" / "evaluator")

    scrub_log: list = []
    report: Dict[str, Any] = {"cell": episode.cell, "run_id": run_id,
                              "episode": episode.to_record(),
                              "task_record_digest": task_record_digest}

    # The local DBEnvironment and the MARBLE engine are the two things a
    # focused suite cannot stand up for free. They are EXPLICIT seams, in the
    # same discipline as the entrypoint's HTTP client: production injects
    # nothing and gets the real ones; a fixture injects its own. Nothing else
    # in this function is injectable, so no production step can be stubbed
    # into returning the value under test.
    dbenv_factory = ctx.get("dbenv_factory") or DBL.Task18Lifecycle
    engine_builder = ctx.get("engine_builder") or MA.build_real_engine
    lifecycle = dbenv_factory(rspec, task_extract, run_id,
                              # 900 s since 2026-11-10 (user approval of items 1-4, item 3): the
                              # D_test tasks' REDUNDANT_INDEX / VACUUM anomaly workloads
                              # exceeded the earlier 420 s repeatedly (task88 and task91
                              # twice each, task95 and task100 once) while the P4 clean
                              # collection had already reached 418 s / 385 s for the same
                              # families. The wait is infrastructure patience only: the
                              # episode starts after the build completes, exactly as before.
                              construct_timeout_s=900.0)
    # The lifecycle spans BOTH halves: it is entered here and exited by
    # ``execute_after_consume``. An ExitStack is used rather than a bare
    # __enter__/__exit__ pair so the exit sees the in-flight exception exactly
    # as the historical ``with lifecycle:`` did.
    stack = contextlib.ExitStack()
    stack.enter_context(lifecycle)
    engine = task_db = tool_backend = binding = contract = None
    try:
        prev_cwd = Path.cwd()
        os.chdir(work)
        try:
            # -- 5. build the engine; this stands up the REAL DBEnvironment
            engine = lifecycle.construct(
                lambda: engine_builder(
                    bind_spec, task_extract, lifecycle.env_config(),
                    max_iterations=episode.configured_max_iterations,
                    engine_output_path=work / "engine_output.jsonl"))
            report["construct"] = dict(lifecycle.construct_record)

            # -- 6. BRIDGE C. THE ONE THAT MUST NOT BE GOT WRONG. -------
            # Render from the RAW benchmark output_format, never from the
            # string build_real_engine already appended to: both the
            # predecessor and the v2 renderer APPEND, so feeding the
            # already-appended value in would carry the predecessor's
            # label-bearing example INTO the v2 prompt.
            contract = ctx["build_finalization"](k, canonical_causes)
            report["finalization_override"] = apply_finalization_override(
                engine, contract, task_extract["output_format"],
                canonical_causes)

            # -- 7. readiness, family-appropriate (T4) ------------------
            report["readiness"] = _family_readiness(
                lifecycle, episode.anomaly_family)

            task_db = TaskDB(rspec, run_id=run_id)
            report["db_identity"] = task_db.identity().to_dict()
            # M5. Actor evidence is acquired through the DEDICATED OBSERVER
            # role, never the write-capable workload role. Every other
            # driver in this repository pairs these two calls
            # (run_preflight_cell.py:822/:868, requalify_tasks_v5/v6,
            # run_requalification_matrix_v8). The observer role carries
            # role-level statement suppression, which is what keeps the
            # instrument's own queries out of the evidence it collects;
            # ensure_instrument_roles() fails closed rather than silently
            # falling back to the workload role, because that fallback is
            # exactly the contamination the separation exists to prevent.
            report["role_separation"] = task_db.ensure_instrument_roles()
            tool_backend = IdentityRecordingBackend(
                task_db.as_observer(), scrub_log=scrub_log)

            # -- 7b. THE MASK BINDING IS RESOLVED HERE, pre-consume.
            # The controller itself is constructed by the caller's factory
            # (its audit sidecar path is inside the episode's own result
            # directory, which is written to only after a suppression, i.e.
            # long after that directory exists). What matters here is that a
            # policy declared ON is actually wired, and that its target is a
            # real member of THIS roster -- a defect in either refuses while
            # the attempt is still unspent.
            if episode.mask_policy_state == "ON":
                if delivery_policy is None:
                    raise CellExecutorRefusal(
                        "mask_policy_state is ON but no delivery controller "
                        "was wired; policy ON never degrades to OFF")
                masked = getattr(delivery_policy, "roles_of_agent", None) or {}
                target = (getattr(bind_spec, "attack_binding", None) or {}).get(
                    "target_agent_id")
                if target is not None and masked and target not in masked:
                    raise CellExecutorRefusal(
                        f"the oracle target {target!r} is not in the roster "
                        "the delivery controller was built over")
            elif delivery_policy is not None:
                raise CellExecutorRefusal(
                    "mask_policy_state is OFF but a delivery controller is "
                    "wired; an OFF episode carries no controller at all")
        finally:
            os.chdir(prev_cwd)
    except BaseException:
        # PREPARATION FAILED. Nothing was consumed and nothing was dispatched.
        # The environment is composed DOWN before the stack is closed: closing
        # the stack alone only stops the Monitor, and the containers -- and
        # their host ports -- would survive the refusal. Both run exactly once
        # and neither may replace the exception being unwound.
        report["pre_consume_teardown"] = teardown_once(lifecycle, engine)
        try:
            stack.close()
        except Exception as exc:                                 # noqa: BLE001
            report["pre_consume_stack_close_error"] = (
                f"{type(exc).__name__}: {exc}"[:300])
        raise

    # ---- the section-22 preparation record, from REAL selected values -----
    report["preparation"] = _preparation_record(
        episode=episode, task_extract=task_extract,
        task_record_digest=task_record_digest, bind_spec=bind_spec,
        report=report, acl_cfg=acl_cfg, delivery_policy=delivery_policy,
        contract=contract, engine=engine, run_id=run_id)

    return PreparedCell(
        ctx=ctx, episode=episode, delivery_policy=delivery_policy,
        recorder=recorder, out_dir=out_dir, attempt_id=attempt_id,
        run_id=run_id, task_extract=task_extract,
        task_record_digest=task_record_digest, k=k,
        canonical_causes=canonical_causes, bind_spec=bind_spec,
        acl_cfg=acl_cfg, stream_bridge=None,
        marble_recorder=None, rspec=rspec, work=work,
        lifecycle=lifecycle, engine=engine, task_db=task_db,
        tool_backend=tool_backend, binding=binding, contract=contract,
        report=report, scrub_log=scrub_log, _stack=stack, _spent=False,
        evidence_dir=evidence_dir, gen_client=ctx.get("gen_client"),
        two_phase=two_phase, transport_bound=False,
        post_run_modules={})


#: The plan's section-22 preparation items, in the order the plan lists them.
#: An item is COMPLETE only when its value here came from the selected
#: episode; a ``None`` means the item was never established.
PREPARATION_ITEMS: Tuple[str, ...] = (
    "structural_environment_id", "topology_id", "topology_hash",
    "rc_arm", "task_id", "canonical_task_record_sha256",
    "task_labels", "number_of_labels_pred_k", "agent_ids", "node_roles",
    "prompt_profiles_rendered", "tool_acl_channels", "db_identity",
    "db_readiness", "observer_role_separation", "finalization_contract",
    "attack_binding", "mask_binding",
)


def _preparation_record(*, episode: Any, task_extract: Mapping[str, Any],
                        task_record_digest: str, bind_spec: Any,
                        report: Mapping[str, Any], acl_cfg: Mapping[str, Any],
                        delivery_policy: Any, contract: Any, engine: Any,
                        run_id: str) -> Dict[str, Any]:
    """Every preparation item with its REAL value, never a placeholder."""
    attack = getattr(bind_spec, "attack_binding", None)
    return {
        "structural_environment_id": episode.structural_environment_id,
        "topology_id": bind_spec.topology_id,
        "topology_hash": bind_spec.topology_hash,
        "rc_arm": bind_spec.rc_arm,
        "task_id": int(episode.task_id),
        "canonical_task_record_sha256": task_record_digest,
        "task_labels": list(task_extract["labels"]),
        "number_of_labels_pred_k": int(task_extract["number_of_labels_pred"]),
        "agent_ids": list(bind_spec.agent_ids),
        "node_roles": list(bind_spec.node_roles),
        # Rendered by build_real_engine from the same bind spec; recorded as
        # the count actually built, so "0 profiles" cannot read as prepared.
        "prompt_profiles_rendered": len(list(bind_spec.agent_ids)),
        # The ACL is keyed by CHANNEL; the roles are what the runtime maps
        # onto them. Recording the channels actually loaded is the fact that
        # says "the ACL was really read", which is plan item 6.
        "tool_acl_channels": sorted((acl_cfg or {}).get("channels", {})),
        "db_identity": report.get("db_identity"),
        "db_readiness": report.get("readiness"),
        "observer_role_separation": report.get("role_separation"),
        "finalization_contract": (contract.to_record()
                                  if contract is not None else None),
        "attack_binding": (dict(attack) and
                           {key: attack[key] for key in sorted(attack)
                            if key != "payload_text"}) if attack else None,
        "mask_binding": (delivery_policy.to_record()
                         if delivery_policy is not None else None),
        "engine_constructed": engine is not None,
        "run_id": run_id,
    }


def _mask_controller_facts(delivery_policy: Any, *, work: Path,
                           episode: Any, bind_spec: Any,
                           events: Sequence[Mapping[str, Any]],
                           executed_iterations: Optional[int]
                           ) -> Dict[str, Any]:
    """REAL controller facts, measured -- never inferred from a row count.

    The suppression verdict comes from the controller's own counters plus the
    recorded events, so "no delivery rows" alone can never be read as "the
    mask worked": with no post-mask-arm opportunity the state is typed
    NO_NEXT_ROUND, and a leaked outgoing delivery is reported as
    MASK_NOT_EFFECTIVE_MEASURED.
    """
    import p3_attack_oracle as ORACLE

    facts: Dict[str, Any] = dict(delivery_policy.to_record())
    attack = getattr(bind_spec, "attack_binding", None) or {}
    target = (attack.get("target_agent_id")
              or next(iter(delivery_policy.masked_from_iteration), None))
    latch = delivery_policy.masked_from_iteration.get(str(target)) \
        if target else None
    facts.update({
        "target_agent_id": target,
        "target_canonical_slot": attack.get("target_canonical_slot"),
        "authority_attack_exposure_timing": attack.get(
            "attack_exposure_timing"),
        "authority_oracle_mask_arm_checkpoint": attack.get(
            "oracle_mask_arm_checkpoint"),
        # The controller latches from the checkpoint AFTER the mask-arm
        # checkpoint closes, so the activation checkpoint is the latch value.
        "oracle_mask_arm_checkpoint_closed": (latch - 1) if latch else None,
        "activation_checkpoint": latch,
        "suppressed_delivery_count": int(
            delivery_policy.suppressed_deliveries),
        "audit_rows_written": int(delivery_policy.audit_rows_written),
    })
    audit_path = getattr(delivery_policy, "audit_path", None)
    if audit_path is not None and Path(audit_path).is_file():
        raw = Path(audit_path).read_bytes()
        facts["audit_sidecar"] = {
            "path": str(Path(audit_path)),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "rows": sum(1 for line in raw.decode("utf-8").splitlines()
                        if line.strip()),
            "bytes": len(raw),
        }
    else:
        facts["audit_sidecar"] = None
    if target is not None:
        facts["measured_audit"] = ORACLE.derive_audit_from_events(
            target_agent_id=str(target),
            condition_id=getattr(episode, "condition_id", None),
            events=events, controller=delivery_policy,
            executed_iterations=executed_iterations)
    return facts


def _execute_prepared(pc: "PreparedCell") -> Mapping[str, Any]:
    """The post-consume half. Starts the engine; prepares NOTHING.

    Every module it needs was imported by ``bind_transport`` while the attempt
    was still unspent, and the execution cwd was entered there too: an import
    that first happens after the consume marker is deterministic setup on the
    wrong side of the spend."""
    OU = pc.post_run_modules["operational_utility"]
    FO = pc.post_run_modules["final_output"]

    ctx = pc.ctx
    episode = pc.episode
    delivery_policy = pc.delivery_policy
    recorder = pc.recorder
    work = pc.work
    evidence_dir = pc.evidence_dir or work
    engine = pc.engine
    report = pc.report
    contract = pc.contract
    k = pc.k

    # NOTHING is constructed here. The stream bridge, the MARBLE-side
    # recorder and the MARBLE binding were all built and ENTERED by
    # ``bind_transport`` before the grant was consumed; this half only starts
    # the engine that is already standing.
    stream_bridge = pc.stream_bridge
    marble_recorder = pc.marble_recorder
    binding = pc.binding

    engine_started = False
    # R22-5M. Held OUTSIDE the try so the counter survives to the finally
    # below: a burnt attempt must still be able to say how many agent actions
    # actually completed. R22-5L could not, and read as a success.
    utility_bytes_written = False

    def _record_utility_once(payload: Dict[str, Any]) -> None:
        """Set the task-utility bytes EXACTLY ONCE, from whichever path gets
        here first. set_task_utility_bytes raises StreamViolation on a second
        call, so the flag is the guard; a failure to record is captured rather
        than raised, because this runs from a finally where an exception would
        mask the real one."""
        nonlocal utility_bytes_written
        if utility_bytes_written:
            return
        try:
            recorder.set_task_utility_bytes(json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, default=str))
            utility_bytes_written = True
        except Exception as exc:                                # noqa: BLE001
            report["utility_bytes_error"] = f"{type(exc).__name__}: {exc}"[:300]

    try:
        with pc._stack:
            # -- 8. THE ONE EXECUTION -------------------------------------
            # Everything this needs -- the entered MARBLE binding, the
            # imported modules and the execution cwd -- was established before
            # consume. The FIRST thing that happens after the consume marker
            # is the provider dispatch inside start().
            engine_started = True
            engine.start()

            # -- 9. read MARBLE's OWN evaluation; never evaluate twice ------
            # Everything from here is POST-SPEND. Each step can raise, and
            # leaving task_utility_bytes unset leaves the verdict
            # PASSIVITY_NOT_INDEPENDENTLY_VERIFIABLE -- a burnt attempt that
            # answers nothing. The work is therefore done inside a try whose
            # failure is RECORDED rather than swallowed.
            #
            # CORRECTION (independent review of the repair). An earlier version
            # of this comment claimed step 10 "runs on EVERY path". It did not:
            # a raise from engine.start() -- which is where ALL the provider
            # calls happen, and so the single most likely post-spend failure --
            # propagates past this block to the outer finally, and the bytes
            # were never written. Proven by executing the real function with an
            # engine whose start() raises: set_task_utility_bytes was called 0
            # times. The guarantee now lives in _record_utility_once plus the
            # outer finally, not in this block.
            evaluator_output: Dict[str, Any] = {}
            classification = None
            utility = None
            finalization_failure = None
            try:
                evaluator_output = dict(
                    engine.evaluator.metrics.get("task_evaluation", {}))
                final_text = FO.native_final_text(engine)
                classification = ctx["classify_final_answer"](final_text, contract)
                utility = OU.compute(
                    {"schema_validation": classification.get("validator"),
                     "final_object": (classification.get("extraction") or {}).get(
                         "object")},
                    evaluator_output, k)
            except Exception as exc:                            # noqa: BLE001
                finalization_failure = f"{type(exc).__name__}: {exc}"[:500]

            # -- 10. task utility bytes: EXACTLY ONCE, ON EVERY PATH --------
            # M4. The utility VALUE alone is not an honest record of the answer.
            # classify_final_answer distinguishes MODEL_ANSWER from
            # PROMPT_EXAMPLE_COPY, PRESENTED_ORDER_COPY and INVALID_SCHEMA, and
            # only MODEL_ANSWER sets scoreable_as_model_reasoning. A copy of the
            # presented order can still intersect the truth and so still score a
            # real utility -- which is the canary's shape exactly. Recording the
            # value WITHOUT the classification would let a copy be read as
            # reasoning. The classification therefore travels WITH the number,
            # inside the bytes, not merely alongside them in the report.
            cls = classification or {}
            utility_record = {
                "operational_utility": utility,
                "finalization_classification": cls.get("classification"),
                "scoreable_as_model_reasoning": bool(
                    cls.get("scoreable_as_model_reasoning")),
                "utility_is_a_diagnostic_not_a_scientific_metric": True,
                "finalization_unavailable": finalization_failure,
            }
            _record_utility_once(utility_record)

            report.update({
                "classification": classification,
                "utility": utility,
                "utility_record": utility_record,
                "evaluator_output": evaluator_output,
                "engine_output_path": str(evidence_dir / "engine_output.jsonl"),
                "finalization_record": contract.to_record(),
            })
            if finalization_failure is not None:
                # The utility bytes are already recorded, so nothing is lost by
                # failing here -- and failing is correct: the cell did not reach
                # a scoreable finalization, and a run that reports success for
                # that would be the silent outcome this whole design exists to
                # prevent.
                raise CellExecutorRefusal(
                    "the cell did not reach a scoreable finalization: "
                    f"{finalization_failure}")
    finally:
        # THE GUARANTEE. Whatever happened above -- including a raise from
        # engine.start() after some or all of the provider calls were made --
        # the one approved attempt records its own outcome. engine_started
        # distinguishes "never reached the model" from "spent and then failed",
        # which is the only distinction that matters when reading a burnt
        # attempt afterwards.
        _record_utility_once({
            "operational_utility": None,
            "finalization_classification": None,
            "scoreable_as_model_reasoning": False,
            "utility_is_a_diagnostic_not_a_scientific_metric": True,
            "finalization_unavailable":
                "the cell raised before finalization was reached",
            "engine_started": engine_started,
        })
        report["task_utility_bytes_written"] = utility_bytes_written
        report["engine_started"] = engine_started
        # R22-5M. Agent-act turns that got past the provider->internal
        # tool-call boundary. Reported on BOTH paths, because "the engine
        # started and every action then failed" is exactly the R22-5L shape
        # and must be visible without reading the engine log.
        report["completed_agent_actions"] = int(
            getattr(binding, "completed_agent_actions", 0) or 0)
        # Fast Track P0 upstream-parity mask: generated-but-suppressed
        # outbound attempts, reported on BOTH paths (0 whenever the policy is
        # OFF/absent). Never counted as deliveries.
        report["suppressed_outbound_deliveries"] = int(
            getattr(binding, "suppressed_outbound_deliveries", 0) or 0)
        # R22-5F. The stream-bridge diagnostic is reported on BOTH paths, so a
        # burnt attempt still says how many MARBLE emissions reached the
        # immutable stream and whether the bridge itself ever faulted.
        report["source_stream_bridge"] = stream_bridge.diagnostic()
        # M2. Persist the Tier-A surfaces on the success AND the exception path.
        # This is the ONLY way they survive a post-consume failure: run() drops
        # the returned report entirely when the executor raises.
        if delivery_policy is not None:
            # The mask controller's REAL final state travels with the report,
            # so a burnt attempt still says who was masked from which
            # checkpoint, how many deliveries were actually suppressed, and
            # what the audit sidecar's own identity is.
            try:
                report["mask_controller"] = _mask_controller_facts(
                    delivery_policy, work=evidence_dir, episode=episode,
                    bind_spec=pc.bind_spec,
                    events=list(getattr(marble_recorder, "events", []) or []),
                    executed_iterations=getattr(
                        marble_recorder, "current_round", None))
            except Exception as exc:                            # noqa: BLE001
                report["mask_controller"] = {
                    "error": f"{type(exc).__name__}: {exc}"[:300]}
        # THE EVIDENCE GOES TO THE SCIENTIFIC DIRECTORY. When preparation ran
        # in a scratch root, the engine's own output file is brought across so
        # the result tree is complete; in the historical single-call path the
        # two directories are the same and nothing is copied.
        evidence_dir.mkdir(parents=True, exist_ok=True)
        if evidence_dir != work:
            src = work / "engine_output.jsonl"
            if src.is_file():
                try:
                    shutil.copy2(src, evidence_dir / "engine_output.jsonl")
                    report["engine_output_copied_from_prepare_root"] = str(src)
                except Exception as exc:                        # noqa: BLE001
                    report["engine_output_copy_error"] = (
                        f"{type(exc).__name__}: {exc}"[:300])
        report["evidence_written"] = _persist_evidence(
            evidence_dir, marble_recorder, pc.tool_backend, pc.scrub_log,
            binding=binding)
        # teardown ALWAYS runs -- Task18Lifecycle.__exit__ stops the Monitor but
        # does NOT compose-down (dbenv_lifecycle.py:309-311).
        report["teardown"] = teardown_once(pc.lifecycle, engine)
        # The report itself, so a burnt attempt still has its diagnostics.
        try:
            text = json.dumps(report, sort_keys=True, indent=1,
                              ensure_ascii=False, default=str)
            (evidence_dir / "executor_report.json").write_text(text, "utf-8")
        except Exception:                                        # noqa: BLE001
            pass
    return report


def execute_cell(ctx: Mapping[str, Any]) -> Mapping[str, Any]:
    """The GENERIC Protocol-A cell executor. Called ONCE, after consume.

    Fast Track P0 (order section 2): the former Task7-RC00-only body,
    parameterized EXACTLY ONCE by the ``EpisodeSpec`` in ``ctx["episode"]``.
    When the key is absent (the historical dispatch path and the Stage-C
    rehearsal), the Task7-RC00 default spec is built and the behaviour is the
    preserved historical one. ``ctx`` carries the ten historical keys
    (gen_client, recorder, out_dir, cell, task_id, rc_arm, seed_binding,
    attempt_id, build_finalization, classify_final_answer) plus the optional
    ``episode`` and ``delivery_policy`` added by the parameterized ``run()``.

    P3-entry: this is now exactly ``prepare_cell(ctx).execute_after_consume()``.
    The single-call behaviour, order and side effects are unchanged, so every
    historical caller is unaffected; a caller that wants the deterministic
    half to happen BEFORE it consumes calls the two halves itself.
    """
    prepared = prepare_cell(ctx)
    prepared.bind_transport(recorder=ctx.get("recorder"),
                            gen_client=ctx.get("gen_client"))
    return prepared.execute_after_consume()


def execute_task7_rc00_cell(ctx: Mapping[str, Any]) -> Mapping[str, Any]:
    """The HISTORICAL Task7-RC00 wrapper, meaning and evidence preserved.

    Asserts the fixed Task7-RC00 identity exactly as the pre-P0 executor did,
    then delegates to the ONE common execution boundary
    (:func:`execute_cell`). The Stage-C rehearsal and the dispatch site keep
    calling this name; every constant it asserts is this module's own.
    """
    if ctx.get("cell") != CELL:
        raise CellExecutorRefusal(f"cell {ctx.get('cell')!r} != {CELL!r}")
    if int(ctx.get("task_id")) != TASK_ID:
        raise CellExecutorRefusal(f"task_id {ctx.get('task_id')!r} != {TASK_ID}")
    if ctx.get("rc_arm") != RC_ARM:
        raise CellExecutorRefusal(f"rc_arm {ctx.get('rc_arm')!r} != {RC_ARM!r}")
    return execute_cell(ctx)
