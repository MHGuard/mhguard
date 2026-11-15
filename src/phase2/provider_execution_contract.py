"""Provider execution permission and durable budget ledger (R22-5B1 seam S7).

WHAT THIS MODULE IS FOR
=======================

Before R22-5B1 there was no credential path and no provider-execution gate at
all. The machinery for approval tokens, runtime ledger rows and consume markers
existed (``src/phase2/preflight_runtime_ledger.py``,
``src/phase2/preconsume_state.py``) but was attested-only and wired to nothing
on the successor path. This module supplies the missing gate, in the house
style of ``src/phase2/successor_active_contract.py``: a typed error family with
``signal`` constants, plus a NON-RAISING dict wrapper for reporting.

THE CONJUNCTION, STATED ONCE
============================

A provider-backed execution requires ALL of:

1. an independently reviewed ACTIVE provider candidate;
2. a separate explicit user EXECUTION APPROVAL;
3. the ratified task-split successor ACTIVE (user decision D-J6, R22-5B1-J).
   R22-5F CORRECTION, measured: this clause used to name
   ``configs/phase2/task_split_successor_v2.json`` and to state that task 7
   sits in the ACTIVE detector_train partition. Both are stale. The ACTIVE
   split is resolved by ``task_split_active_contract.resolve_active_task_split``
   (the ONE active-state authority; the dead v2-era ``resolve_split_successor``
   was REMOVED at R22-5G), and task 7's measured logical home under that
   ACTIVE split is ``excluded``. The condition still stands and is not
   weakened: without an ACTIVE, independently reviewed split there is no
   authority establishing ANY partition statement about the qualification
   task, so its output could enter a fitting pool. No ad-hoc exclusion is an
   authorised alternative;
4. the credential PRESENT in the process environment;
5. a budget reservation that fits under the hard ceiling;
6. an ABSENT output destination;
7. an UNCONSUMED execution identity.

Each is necessary and none is sufficient. Stated the other way, because these
are the confusions that actually occur:

* key presence grants NOTHING -- it is condition 4 of 7;
* candidate activation grants NOTHING -- it is condition 1 of 7;
* split-successor activation grants NOTHING -- it is condition 3 of 7;
* an available credit balance grants NOTHING -- it is not a condition at all;
* ``ALLOW_EXPENSIVE_API_RUN`` grants NOTHING. It is a CONVERSATIONAL tool-call
  guard (``.claude/hooks/pre_api_cost_guard.py``, a regex over a bash command
  string). It is not a runtime spend ceiling, it cannot bound an in-process
  provider call, and it is deliberately not read anywhere in this module.

CREDENTIAL DISCIPLINE (user decision D-U4)
==========================================

Only PRESENCE is ever computed, and only as ``value is not None and != ""``.
The value is never returned, stored, logged, hashed, length-measured or placed
in any artifact. No ``.env`` file is read or parsed: the credential must be
exported in the shell that launches the approved execution. Candidate identity
must be invariant to key presence, so nothing in this module is ever folded
into a candidate document.

DURABILITY AND CONCURRENCY
==========================

``UsageLedgerV2`` is in-memory and has no lock: a crash resets every budget to
zero, and two threads or two processes can both pass the same check. That is
tolerable for accounting and NOT tolerable for a ceiling. :class:`DurableBudgetLedger`
is file-backed and takes an exclusive ``fcntl.flock`` around the whole
read-modify-write, matching ``src/phase2/preflight_ledger.py:145-165``, so a
hold and the check that authorised it cannot interleave.

NOTHING HERE WAS EXECUTED AGAINST A PROVIDER IN R22-5B1. Provider requests: 0.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

try:
    from .providers.cost_reservation import (HARD_COST_CEILING_USD,
                                             Reservation,
                                             confirmed_pricing_for)
except ImportError:  # src/phase2 itself on sys.path
    from providers.cost_reservation import (  # type: ignore
        HARD_COST_CEILING_USD, Reservation, confirmed_pricing_for)

__all__ = [
    "PROVIDER_EXECUTION_PERMITTED",
    "PROVIDER_NOT_ENABLED",
    "CANDIDATE_NOT_ACTIVE",
    "EXECUTION_APPROVAL_ABSENT",
    "SPLIT_SUCCESSOR_NOT_ACTIVE",
    "CREDENTIAL_ABSENT",
    "COST_CEILING_UNBOUND",
    "DESTINATION_NOT_ABSENT",
    "EXECUTION_ALREADY_CONSUMED",
    "ProviderExecutionError",
    "ProviderNotEnabled",
    "CandidateNotActive",
    "ExecutionApprovalAbsent",
    "SplitSuccessorNotActive",
    "CredentialAbsentAtGate",
    "CostCeilingUnbound",
    "DestinationNotAbsent",
    "ExecutionAlreadyConsumed",
    "BudgetHoldRecord",
    "DurableBudgetLedger",
    "credential_is_present",
    "assert_execution_permitted",
    "provider_run_eligibility",
    # R22-5B1-J2 (UD-K2): read-only resolution of the gate's non-credential
    # inputs, and the immutable input record the entrypoint evaluates.
    "PROVIDER_ACTIVE_SELECTOR_REL",
    "PROVIDER_ACTIVE_SELECTOR_SCHEMA",
    "PROVIDER_ACTIVE_STATUS",
    "LOCAL_STATE_ROOT_REL",
    "EXECUTION_APPROVAL_FILENAME",
    "EXECUTION_APPROVAL_SCHEMA",
    "ACTIVE_SPLIT_REL",
    "GATE_PRECONDITIONS_IN_ORDER",
    "GATE_CONDITIONS_IN_ORDER",
    "CandidateResolution",
    "ApprovalResolution",
    "SplitResolution",
    "GateInputs",
    "resolve_active_provider_candidate",
    "resolve_execution_approval",
    "consume_marker_path_for",
    "legacy_consume_marker_path_for",
    "UNRESOLVED_NO_APPROVED_GRANT",
]

PROVIDER_EXECUTION_PERMITTED = "PROVIDER_EXECUTION_PERMITTED"
PROVIDER_NOT_ENABLED = "PROVIDER_NOT_ENABLED"
CANDIDATE_NOT_ACTIVE = "CANDIDATE_NOT_ACTIVE"
EXECUTION_APPROVAL_ABSENT = "EXECUTION_APPROVAL_ABSENT"
SPLIT_SUCCESSOR_NOT_ACTIVE = "SPLIT_SUCCESSOR_NOT_ACTIVE"
CREDENTIAL_ABSENT = "CREDENTIAL_ABSENT"
COST_CEILING_UNBOUND = "COST_CEILING_UNBOUND"
DESTINATION_NOT_ABSENT = "DESTINATION_NOT_ABSENT"
EXECUTION_ALREADY_CONSUMED = "EXECUTION_ALREADY_CONSUMED"


class ProviderExecutionError(Exception):
    """Base of the fail-closed family. Never raised directly."""

    signal = "PROVIDER_EXECUTION_ERROR"


class ProviderNotEnabled(ProviderExecutionError):
    signal = PROVIDER_NOT_ENABLED


class CandidateNotActive(ProviderExecutionError):
    signal = CANDIDATE_NOT_ACTIVE


class ExecutionApprovalAbsent(ProviderExecutionError):
    signal = EXECUTION_APPROVAL_ABSENT


class SplitSuccessorNotActive(ProviderExecutionError):
    """The ratified task-split successor is not ACTIVE (D-J6).

    Ratification is not activation. Until the successor removing tasks 1, 7
    and 24 from detector_train is independently reviewed PASS and ACTIVE, a
    task7-RC00 qualification output could enter D_fit / D_partition /
    D_reference / D_calibration / D_validation / D_test, and that is refused
    here rather than excluded ad hoc downstream.
    """

    signal = SPLIT_SUCCESSOR_NOT_ACTIVE


class CredentialAbsentAtGate(ProviderExecutionError):
    signal = CREDENTIAL_ABSENT


class CostCeilingUnbound(ProviderExecutionError):
    signal = COST_CEILING_UNBOUND


class DestinationNotAbsent(ProviderExecutionError):
    signal = DESTINATION_NOT_ABSENT


class ExecutionAlreadyConsumed(ProviderExecutionError):
    signal = EXECUTION_ALREADY_CONSUMED


# --------------------------------------------------------------------------
# Credential presence -- PRESENCE ONLY, never the value
# --------------------------------------------------------------------------

#: The COMPLETE set of credential-related keys a candidate document may carry
#: (user decision D-U4). Anything else -- a presence flag, a value, a prefix, a
#: suffix, a hash, a .env path -- is forbidden at any depth.
PERMITTED_CANDIDATE_CREDENTIAL_KEYS = (
    "key_required_at_execution",
    "credential_source",
    "credential_env_var_name",
)


def candidate_credential_block(env_var_name: str) -> Mapping[str, Any]:
    """The ONLY credential representation a candidate may carry.

    Returned as a function of the env-var NAME alone. It does not read the
    environment, so the block -- and therefore the candidate identity computed
    over it -- is INVARIANT to whether the credential is absent, present, or
    rotated to a different value. That invariance is structural here rather
    than a convention a builder has to remember, which is the point: the
    R22-5B0 candidate baked ``user_manual_key_presence_report: "ABSENT"`` into
    its identity chain, so a key appearing would have changed the candidate's
    identity without changing anything scientific about it.
    """
    if not env_var_name:
        raise CredentialAbsentAtGate(
            "an environment-variable NAME is required to build the credential "
            "block; the block never contains a value")
    return {
        "key_required_at_execution": True,
        "credential_source": "process_environment",
        "credential_env_var_name": str(env_var_name),
    }


def credential_is_present(
        env_var_name: str,
        environ_reader: Optional[Callable[[str], Optional[str]]] = None,
) -> bool:
    """True iff the named variable is set and non-empty.

    The value is read into a local, tested for emptiness, and discarded. It is
    never returned, stored, logged, hashed or measured. There is deliberately
    no function in this module that returns a credential value, and no ``.env``
    file is opened or parsed anywhere.
    """
    if not env_var_name:
        raise CredentialAbsentAtGate(
            "no credential environment-variable NAME was supplied; the gate "
            "never guesses a name")
    reader = environ_reader or (lambda name: os.environ.get(name))
    value = reader(env_var_name)
    return value is not None and value != ""


# --------------------------------------------------------------------------
# Durable, lock-protected budget ledger
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BudgetHoldRecord:
    """Handle for one accepted reservation."""

    hold_id: str
    reserved_usd: float
    model_snapshot: str
    reserved_prompt_tokens: int
    reserved_completion_tokens: int


class DurableBudgetLedger:
    """File-backed spend ledger with an exclusive lock around every mutation.

    State shape::

        {"schema": "mhguard-provider-budget-ledger-v1",
         "hard_ceiling_usd": 5.0,
         "settled_usd": 0.0,
         "holds": {hold_id: {...}},
         "events": [...]}

    ``committed_usd()`` is settled spend PLUS every outstanding hold, so a
    concurrent reservation cannot be authorised twice against the same
    headroom.
    """

    SCHEMA = "mhguard-provider-budget-ledger-v1"

    def __init__(self, path: Any, *,
                 hard_ceiling_usd: float = HARD_COST_CEILING_USD,
                 ceiling_mode: str = "enforced",
                 sync_policy: bool = False) -> None:
        self.path = Path(path)
        if hard_ceiling_usd <= 0:
            raise CostCeilingUnbound(
                f"hard ceiling must be positive, got {hard_ceiling_usd}: an "
                f"unbounded ceiling is not a ceiling")
        import math
        if not math.isfinite(float(hard_ceiling_usd)):
            raise CostCeilingUnbound("cost reference must be finite")
        self.hard_ceiling_usd = float(hard_ceiling_usd)
        if ceiling_mode not in ("enforced", "report_only"):
            raise ValueError("unknown cost ceiling mode")
        self.ceiling_mode = ceiling_mode
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({
                "schema": self.SCHEMA,
                "hard_ceiling_usd": self.hard_ceiling_usd,
                "ceiling_mode": self.ceiling_mode,
                "settled_usd": 0.0,
                "holds": {},
                "events": [],
            }, indent=2, sort_keys=True), encoding="utf-8")
        if sync_policy:
            self.update_cost_policy(hard_ceiling_usd=self.hard_ceiling_usd,
                                    ceiling_mode=self.ceiling_mode)

    def update_cost_policy(self, *, hard_ceiling_usd: float, ceiling_mode: str) -> None:
        """Explicit authorized policy update; preserve spend, holds and history."""
        import math
        value = float(hard_ceiling_usd)
        if not math.isfinite(value) or value <= 0 or ceiling_mode not in ("enforced", "report_only"):
            raise ValueError("cost reference must be finite/positive with a known mode")
        def apply(data):
            previous = {"hard_ceiling_usd": data["hard_ceiling_usd"],
                        "ceiling_mode": data.get("ceiling_mode", "enforced")}
            current = {"hard_ceiling_usd": value, "ceiling_mode": ceiling_mode}
            if previous != current:
                data.update(current)
                data["cost_reference_exceeded_logged"] = False
                data["events"].append({"event": "cost_policy_updated", "previous": previous,
                                       "current": current, "reason": "explicit_user_authorized_policy"})
        self._mutate(apply)
        self.hard_ceiling_usd, self.ceiling_mode = value, ceiling_mode

    def cost_summary(self) -> dict:
        data = self._read()
        held = sum(float(h["reserved_usd"]) for h in data["holds"].values())
        return {"reference_usd": data["hard_ceiling_usd"],
                "ceiling_mode": data.get("ceiling_mode", "enforced"),
                "settled_usd": data["settled_usd"], "held_usd": held,
                "reference_exceeded": float(data["settled_usd"]) + held > float(data["hard_ceiling_usd"])}

    # -- locking -----------------------------------------------------------
    def _mutate(self, fn: Callable[[dict], Any]) -> Any:
        with open(self.path, "r+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                data = json.load(handle)
                if data.get("schema") != self.SCHEMA:
                    raise CostCeilingUnbound(
                        f"budget ledger at {self.path} has schema "
                        f"{data.get('schema')!r}, expected {self.SCHEMA!r}")
                result = fn(data)
                handle.seek(0)
                handle.truncate()
                json.dump(data, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
                return result
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _read(self) -> dict:
        with open(self.path, "r", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH)
            try:
                return json.load(handle)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    # -- protocol ----------------------------------------------------------
    def committed_usd(self) -> float:
        """Settled spend plus every outstanding hold."""
        data = self._read()
        held = sum(float(h["reserved_usd"]) for h in data["holds"].values())
        return float(data["settled_usd"]) + held

    def hold(self, reservation: Reservation) -> BudgetHoldRecord:
        """Atomically re-check the ceiling and record the hold.

        The ceiling is checked AGAIN here, under the lock, even though
        ``reserve_worst_case`` already checked it. Between those two moments
        another process may have taken headroom, and a check that is not
        inside the lock that grants the resource is not a check.
        """
        hold_id = uuid.uuid4().hex

        def _apply(data: dict) -> BudgetHoldRecord:
            held = sum(float(h["reserved_usd"]) for h in data["holds"].values())
            projected = float(data["settled_usd"]) + held + reservation.reserved_usd
            ceiling = float(data["hard_ceiling_usd"])
            if projected > ceiling and data.get("ceiling_mode", "enforced") != "report_only":
                raise CostCeilingUnbound(
                    f"hold refused under lock: projected USD {projected:.6f} "
                    f"exceeds hard ceiling USD {ceiling:.2f}. Nothing was "
                    f"dispatched and nothing was billed")
            if projected > ceiling and not data.get("cost_reference_exceeded_logged", False):
                data["events"].append({"event": "cost_reference_exceeded", "reference_usd": ceiling,
                                       "projected_usd": projected, "action": "CONTINUE"})
                data["cost_reference_exceeded_logged"] = True
            data["holds"][hold_id] = {
                "reserved_usd": reservation.reserved_usd,
                "model_snapshot": reservation.model_snapshot,
                "reserved_prompt_tokens": reservation.reserved_prompt_tokens,
                "reserved_completion_tokens": reservation.reserved_completion_tokens,
                "estimator": reservation.estimator,
            }
            data["events"].append({"event": "hold", "hold_id": hold_id,
                                   "reserved_usd": reservation.reserved_usd})
            return BudgetHoldRecord(
                hold_id=hold_id,
                reserved_usd=reservation.reserved_usd,
                model_snapshot=reservation.model_snapshot,
                reserved_prompt_tokens=reservation.reserved_prompt_tokens,
                reserved_completion_tokens=reservation.reserved_completion_tokens,
            )

        return self._mutate(_apply)

    def settle(self, hold: BudgetHoldRecord, *,
               prompt_tokens: Optional[int],
               completion_tokens: Optional[int]) -> float:
        """Book actual spend and release the unused remainder.

        If the provider reported no usage, the hold settles at the RESERVED
        amount. A call that billed but reported nothing must not become free.
        """
        def _apply(data: dict) -> float:
            record = data["holds"].pop(hold.hold_id, None)
            if record is None:
                raise CostCeilingUnbound(
                    f"unknown or already-resolved hold {hold.hold_id!r}")
            if prompt_tokens is None or completion_tokens is None:
                actual = float(hold.reserved_usd)
                basis = "unreported_usage_settled_at_reservation"
            else:
                pricing = confirmed_pricing_for(hold.model_snapshot)
                actual = pricing.usd_for(int(prompt_tokens),
                                         int(completion_tokens))
                basis = "provider_reported"
            data["settled_usd"] = float(data["settled_usd"]) + actual
            data["events"].append({
                "event": "settle", "hold_id": hold.hold_id,
                "actual_usd": actual, "basis": basis,
                "released_usd": float(hold.reserved_usd) - actual,
            })
            return actual

        return self._mutate(_apply)

    def release(self, hold: BudgetHoldRecord) -> None:
        """Release a hold in full. Used when no typed response arrived."""
        def _apply(data: dict) -> None:
            if data["holds"].pop(hold.hold_id, None) is None:
                return None
            data["events"].append({"event": "release", "hold_id": hold.hold_id,
                                   "released_usd": float(hold.reserved_usd)})
            return None

        self._mutate(_apply)


# --------------------------------------------------------------------------
# The execution gate
# --------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_execution_permitted(
        *,
        provider_name: str,
        enabled_providers: Any,
        candidate_active: bool,
        execution_approval_granted: bool,
        split_successor_active: bool,
        credential_env_var_name: str,
        output_destination: Any,
        consume_marker_path: Any,
        hard_ceiling_usd: float = HARD_COST_CEILING_USD,
        environ_reader: Optional[Callable[[str], Optional[str]]] = None,
) -> Mapping[str, Any]:
    """Raise unless ALL SEVEN conditions hold. Returns a redacted record.

    ``split_successor_active`` has NO default on purpose: a caller must state
    the split-successor state explicitly, so the condition cannot be skipped
    by omission (D-J6). The returned mapping never contains a credential
    value, only the variable NAME and a boolean presence flag, and it is never
    written into a candidate document.
    """
    if provider_name not in enabled_providers:
        raise ProviderNotEnabled(
            f"provider {provider_name!r} is not enabled; enabled: "
            f"{sorted(enabled_providers)}")
    if not candidate_active:
        raise CandidateNotActive(
            "no independently reviewed ACTIVE provider candidate: activation "
            "is a separate, separately reviewed step and is not implied by "
            "packaging a candidate")
    if not execution_approval_granted:
        raise ExecutionApprovalAbsent(
            "explicit user EXECUTION APPROVAL is absent. Candidate "
            "activation is not execution approval, credential presence is not "
            "execution approval, and available credit is not execution "
            "approval")
    if split_successor_active is not True:
        raise SplitSuccessorNotActive(
            "the ratified task-split successor is not ACTIVE with "
            "independent review PASS. The qualification path resolves the "
            "ACTIVE task split through "
            "task_split_active_contract.resolve_active_task_split (the ONE "
            "active-state authority); split_successor_v3 is used only as the "
            "strict immutable-content parser that chain binds, and the v2-era "
            "resolver is retained historical and is consulted by nothing. "
            "Without that ACTIVE authority no partition statement about the "
            "qualification task is established at all, so its output could "
            "enter a fitting, reference, calibration, monitoring, dev or test "
            "partition. Refused BEFORE any network operation. No ad-hoc "
            "exclusion is an authorised alternative (D-J6)")
    if not credential_is_present(credential_env_var_name, environ_reader):
        raise CredentialAbsentAtGate(
            f"credential environment variable {credential_env_var_name} is "
            f"not set. Refused BEFORE any network operation and before any "
            f"budget is consumed. No .env file is read or parsed")
    if hard_ceiling_usd <= 0:
        raise CostCeilingUnbound(
            f"hard ceiling must be positive, got {hard_ceiling_usd}")
    if output_destination is None:
        # R22-5B1-J2: an UNSPECIFIED destination is not an ABSENT one. The
        # condition requires a named, absent path; nothing is ever created
        # at a default location.
        raise DestinationNotAbsent(
            "no output destination was specified; condition 6 requires a "
            "named destination that does not yet exist, and a run never "
            "invents a default location")
    destination = Path(output_destination)
    if destination.exists():
        raise DestinationNotAbsent(
            f"output destination {destination} already exists; a run never "
            f"overwrites an existing result directory")
    marker = Path(consume_marker_path)
    if marker.exists():
        raise ExecutionAlreadyConsumed(
            f"consume marker {marker} exists: this execution identity has "
            f"already been used and is never reusable")

    return {
        "signal": PROVIDER_EXECUTION_PERMITTED,
        "provider": provider_name,
        "credential_env_var_name": credential_env_var_name,
        "credential_present": True,
        "credential_value_read": False,
        "split_successor_active": True,
        "hard_ceiling_usd": float(hard_ceiling_usd),
        "conditions_checked": 7,
    }


def provider_run_eligibility(**kwargs: Any) -> Mapping[str, Any]:
    """Non-raising wrapper: returns a typed verdict dict.

    Mirrors ``successor_active_contract``'s reporting style so a caller can
    print a verdict without catching. It is a REPORT, never a permission.
    """
    try:
        return dict(assert_execution_permitted(**kwargs))
    except ProviderExecutionError as exc:
        return {"signal": exc.signal, "eligible": False, "detail": str(exc)}


# --------------------------------------------------------------------------
# R22-5B1-J2 (UD-K2): resolution of the gate's NON-CREDENTIAL inputs
# --------------------------------------------------------------------------
#
# The seven conditions were implemented and unit-tested at Commit J, and
# reached by NOTHING in production (R22-5B1-K, the F-RUNTIME-ENV-GUARD-NOT-
# WIRED-01 shape again). The entrypoint now resolves every non-credential
# input through the read-only functions below, freezes them into
# :class:`GateInputs`, and evaluates :func:`assert_execution_permitted`
# BEFORE any output directory is created, any credential value is read, any
# budget is reserved, any provider/transport is constructed, any HTTPS request
# can occur, MARBLE starts, or any ledger row / consume marker is written.
#
# Every resolver here is READ-ONLY, environment-blind and fail-closed: a
# missing or malformed document resolves to "not active / not granted", never
# to an exception that a caller could mistake for a transient fault, and never
# to a fallback document. There is NO fallback from the provider selector to
# the mock successor selector or to the predecessor selector.

#: The ACTIVE provider candidate selector. ABSENT today. Its existence,
#: schema, status, independent review and identity are condition 1.
PROVIDER_ACTIVE_SELECTOR_REL = "configs/phase2/provider_qualification_active_release.json"
PROVIDER_ACTIVE_SELECTOR_SCHEMA = "mhguard-r22-5b1-provider-candidate-selector-ACTIVE-v1"
PROVIDER_ACTIVE_STATUS = "ACTIVE_PROVIDER_CANDIDATE"

#: Gitignored local state root. Approval records and consume markers live
#: under ``<root>/<candidate_identity_sha256>/`` -- the SAME convention as the
#: predecessor's ``.research/local/preflight/<contract_sha>/``.
LOCAL_STATE_ROOT_REL = ".research/local/provider_qualification"
EXECUTION_APPROVAL_FILENAME = "EXECUTION_APPROVAL.json"
EXECUTION_APPROVAL_SCHEMA = "mhguard-provider-execution-approval-v1"

#: R22-5G: the DEAD v2-era split path is REMOVED. ``SPLIT_SUCCESSOR_REL``
#: (``configs/phase2/task_split_successor_v2.json``) and ``resolve_split_successor``
#: had zero production call sites -- condition 3 is resolved by
#: ``task_split_active_contract.resolve_active_task_split`` -- and the two reasons
#: CL-121 gave for retaining them were re-measured and did not hold:
#:   * the entrypoint's ``PREDECESSOR_INACTIVE_STATE_RESOLVERS_NOT_CONSULTED``
#:     declaration is a NEGATIVE one, and the ratified v6/v9 verifiers compare it
#:     as a string list and count its AST call sites (0). None asserts that the
#:     named function EXISTS, so removing it falsifies nothing and forces no edit
#:     to any ratified verifier. That declaration is therefore left untouched and
#:     its historical candidates keep verifying exactly as they did;
#:   * the "live test proves it by monkeypatching" argument required a test that
#:     has been unrunnable since the selector was written at CL-108.
#: The v2 successor FILE is untouched and remains the historical predecessor.
#: ``ACTIVE_SPLIT_REL`` below is NOT part of the removal: it is live, read by
#: ``split_successor_v3`` and by the entrypoint's ``LEGACY_V1_SPLIT_REL``.
ACTIVE_SPLIT_REL = "configs/phase2/task_split.json"

#: Evaluated FIRST, before the seven conditions: the provider must be
#: enabled for the bound profile. It is a PRECONDITION of the gate, not one
#: of the seven numbered conditions, and it is counted separately so that
#: ``conditions_checked == 7`` stays exact.
GATE_PRECONDITIONS_IN_ORDER = (
    ("provider_enabled", PROVIDER_NOT_ENABLED),
)

#: The SEVEN conditions, in the order :func:`assert_execution_permitted`
#: evaluates them after the precondition. Data, so a report can name the
#: condition a denial hit; its length is pinned to seven by the candidate
#: documents (``conditions_required: 7``).
GATE_CONDITIONS_IN_ORDER = (
    ("active_provider_candidate", CANDIDATE_NOT_ACTIVE),
    ("user_execution_approval", EXECUTION_APPROVAL_ABSENT),
    ("task_split_successor_activation", SPLIT_SUCCESSOR_NOT_ACTIVE),
    ("credential_present", CREDENTIAL_ABSENT),
    ("hard_cost_ceiling_bound", COST_CEILING_UNBOUND),
    ("destination_absent", DESTINATION_NOT_ABSENT),
    ("execution_identity_unconsumed", EXECUTION_ALREADY_CONSUMED),
)

_HEX64_CHARS = frozenset("0123456789abcdef")


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and set(value) <= _HEX64_CHARS)


def _strict_read_json(path: Path) -> Any:
    """Strict JSON (duplicate keys and trailing content refused) or None."""
    def no_dupes(pairs):
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate key {k!r}")
            out[k] = v
        return out
    try:
        text = path.read_text("utf-8")
        obj, idx = json.JSONDecoder(object_pairs_hook=no_dupes).raw_decode(text)
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if text[idx:].strip():
        return None
    return obj


@dataclass(frozen=True)
class CandidateResolution:
    """Condition 1 input: is an independently reviewed provider candidate
    ACTIVE? ``identity_sha256`` is set only when the selector is valid."""

    active: bool
    state: str
    identity_sha256: Optional[str]
    selector_path: str
    detail: str


@dataclass(frozen=True)
class ApprovalResolution:
    """Condition 2 input: explicit user EXECUTION approval for THIS identity."""

    granted: bool
    state: str
    record_path: Optional[str]
    detail: str


@dataclass(frozen=True)
class SplitResolution:
    """Condition 3 input (D-J6): the ratified split successor is ACTIVE with
    independent review PASS, AND the qualification task is no longer in the
    ACTIVE detector_train partition -- measured from the active split file,
    not inferred from the successor's status alone."""

    active: bool
    state: str
    successor_status: str
    independent_review: str
    task_in_active_detector_train: Optional[bool]
    detail: str


def _full_provider_candidate_resolver():
    """The ONE production authority for condition 1: the MINIMAL direct-selector
    resolver v6 (direct selector -> the package it names -> the current source;
    exactly five boundaries, every binding recomputed from disk, no stored PASS
    trusted, every contract-controlled path proven safe before file access —
    R22-5N-DIRECT-SELECTOR-AND-MINIMAL-RESOLVER-SOURCE-V1).

    Resolvers v5, v4, v3, v2 and v1 are preserved byte-identical as historical
    source and are NOT imported here: the release, activation-contract and
    review-attestation documents they consumed have left the runtime entirely,
    and independent review now happens ONCE, immediately before activation.

    Imported at call time so that importing this module stays side-effect free
    and the import graph stays acyclic (the frozen strict split parser imports
    this module). There is NO fallback: no legacy release/contract parser, no
    v5/v4/v3/v2/v1 resolver, no shallow selector check, no mock selector, no
    historical candidate, no default identity, no directory discovery."""
    try:
        from . import provider_candidate_active_contract_v6 as PCAC6  # package mode
    except ImportError:  # pragma: no cover - flat import mode (scripts put src/phase2 on sys.path)
        import provider_candidate_active_contract_v6 as PCAC6  # type: ignore
    return PCAC6


def production_provider_candidate_resolver():
    """PUBLIC accessor for THE resolver module the production seam uses.

    The reusable candidate builder and verifier bind the production resolver
    through this function instead of naming a version themselves, so the
    repository has exactly ONE place that decides which resolver is production
    and a candidate can never be minted against a resolver that is not the one
    that will resolve it."""
    return _full_provider_candidate_resolver()


def resolve_active_provider_candidate(repo_root: Any) -> CandidateResolution:
    """Read-only. Condition-1 input, resolved by the FULL resolver ONLY.

    R22-5B-PROVIDER-RUNTIME-SEAM-FULL-RESOLVER-AND-NEXT-CANDIDATE-V1: the
    predecessor body of this function recomputed only the selector's schema,
    status, a review-PASS string, the identity shape and the packaged-selector
    hash, so a package mutated after activation still resolved ACTIVE
    (L-PROVIDER-ACTIVATION-RUNTIME-SEAM-INSUFFICIENT-01). It delegates the WHOLE
    resolution to a single resolver module and maps the typed result.

    R22-5N: that module is now ``provider_candidate_active_contract_v6``. The
    predecessor v5 (and, through it, v4) left the production import graph with
    the release / activation-contract / review-attestation chain it read; both
    are preserved byte-identical as historical source. Never falls back to
    another selector or to any weaker check. A selector written in the
    predecessor schema is REFUSED with a typed signal, not parsed by a
    compatibility path. A missing selector is the typed ``ABSENT`` state with
    zero writes.
    """
    resolution = _full_provider_candidate_resolver().resolve_active_provider_candidate(Path(repo_root))
    if resolution.active:
        return CandidateResolution(
            active=True, state="ACTIVE", identity_sha256=resolution.candidate_identity_sha256,
            selector_path=PROVIDER_ACTIVE_SELECTOR_REL,
            detail="FULL resolution passed: " + resolution.detail)
    state = "ABSENT" if resolution.state == "NOT_ACTIVATED" else resolution.state
    return CandidateResolution(
        active=False, state=state, identity_sha256=None,
        selector_path=PROVIDER_ACTIVE_SELECTOR_REL,
        detail=(f"FULL resolution refused [{resolution.signal}]: {resolution.detail}. Activation is a separate, "
                f"independently reviewed, user-opened step and is not implied by packaging a candidate; no fallback "
                f"selector, historical candidate, mock selector or stored PASS string is consulted"))


def resolve_execution_approval(repo_root: Any, identity_sha256: Optional[str],
                               *, cell: str) -> ApprovalResolution:
    """Read-only. An approval is bound to ONE candidate identity and ONE cell."""
    if not _is_sha256(identity_sha256):
        return ApprovalResolution(
            granted=False, state="UNRESOLVABLE_NO_ACTIVE_CANDIDATE",
            record_path=None,
            detail="an execution approval is bound to an ACTIVE candidate "
                   "identity; with no active candidate there is nothing an "
                   "approval could refer to")
    rel = f"{LOCAL_STATE_ROOT_REL}/{identity_sha256}/{EXECUTION_APPROVAL_FILENAME}"
    path = Path(repo_root) / rel
    if not path.is_file():
        return ApprovalResolution(
            granted=False, state="ABSENT", record_path=rel,
            detail=f"no explicit user EXECUTION APPROVAL record at {rel}; "
                   f"candidate activation, credential presence and available "
                   f"credit are each individually insufficient")
    doc = _strict_read_json(path)
    problems = []
    if not isinstance(doc, dict):
        problems.append("record is not a strict JSON object")
        doc = {}
    if doc.get("schema") != EXECUTION_APPROVAL_SCHEMA:
        problems.append(f"schema {doc.get('schema')!r} != {EXECUTION_APPROVAL_SCHEMA!r}")
    if doc.get("approved") is not True:
        problems.append("approved is not exactly true")
    if doc.get("candidate_identity_sha256") != identity_sha256:
        problems.append("record is bound to a different candidate identity")
    if doc.get("cell") != cell:
        problems.append(f"record is bound to cell {doc.get('cell')!r}, not {cell!r}")
    if problems:
        return ApprovalResolution(
            granted=False, state="INVALID", record_path=rel,
            detail="execution approval record present but refused: "
                   + "; ".join(problems))
    return ApprovalResolution(granted=True, state="GRANTED", record_path=rel,
                              detail="explicit user execution approval resolved")


#: Stand-in used when no approved grant has been selected, so no attempt
#: identity exists. It is not a sha256 and can never name a real marker, so the
#: path is unsatisfiable by construction -- and condition 2
#: (``user_execution_approval``) refuses before condition 7 is ever reached.
UNRESOLVED_NO_APPROVED_GRANT = "UNRESOLVED_NO_APPROVED_GRANT"


def consume_marker_path_for(repo_root: Any, identity_sha256: Optional[str],
                            *, cell: str, attempt_id: Optional[str]) -> Path:
    """Where ONE APPROVED ATTEMPT's consume marker lives (gate condition 7).

    ``attempt_id`` is REQUIRED and keyword-only. Before R22-5E the marker was
    keyed on ``(candidate identity, cell)`` alone, so a SECOND separately
    approved attempt for the same cell resolved to the SAME path and was refused
    by condition 7 before it could begin -- while an approval document that
    granted it sat unreadable on disk
    (R-OPTION-D-APPROVAL-SLOT-IS-A-FOURTH-UNDISCRIMINATED-SURFACE-01).

    The full 64 hex is used and never truncated: a truncated token would let two
    distinct grants collide onto one marker path, which is precisely the defect
    being repaired. 64 hex costs 84 characters in a filename and removes the
    question entirely.
    """
    ident = identity_sha256 if _is_sha256(identity_sha256) else "UNRESOLVED_NO_ACTIVE_CANDIDATE"
    scope = attempt_id if _is_sha256(attempt_id) else UNRESOLVED_NO_APPROVED_GRANT
    return (Path(repo_root) / LOCAL_STATE_ROOT_REL / ident
            / f"CONSUMED.{cell}.{scope}")


def legacy_consume_marker_path_for(repo_root: Any,
                                   identity_sha256: Optional[str], *,
                                   cell: str) -> Path:
    """The PREDECESSOR, undiscriminated marker path. READ-ONLY, NEVER WRITTEN.

    Byte-for-byte the predecessor derivation. It is declared here as a
    FIRST-CLASS surface of the successor contract, and it is named by the
    approval document's ``legacy_spent_attempts`` block, so conditioning
    condition 7 on it honours D-VERIFIER-NO-EXISTENCE-CONDITION-ON-UNBOUND-FILES
    -01 rather than skirting it: both the checker and the authority bind this
    file, so it is not an unbound stranger whose mere presence swings a verdict.

    Nothing in this module or the lifecycle module ever writes, moves, renames,
    deletes or truncates it. A successor path can never COLLIDE with it either,
    because every successor name carries a 64-hex attempt_id segment that the
    predecessor name lacks.
    """
    ident = identity_sha256 if _is_sha256(identity_sha256) else "UNRESOLVED_NO_ACTIVE_CANDIDATE"
    return Path(repo_root) / LOCAL_STATE_ROOT_REL / ident / f"CONSUMED.{cell}"


@dataclass(frozen=True)
class GateInputs:
    """The IMMUTABLE record of every non-credential input to the gate.

    Constructed by the entrypoint AFTER read-only resolution and BEFORE any
    side effect; evaluated once by :meth:`evaluate`. It carries no credential
    value: the credential is checked by NAME inside the gate, and only after
    conditions 1-3 hold.
    """

    provider_name: str
    enabled_providers: tuple
    candidate: CandidateResolution
    approval: ApprovalResolution
    split: SplitResolution
    credential_env_var_name: str
    output_destination: Optional[str]
    consume_marker_path: str
    hard_ceiling_usd: float
    cell: str
    task_id: int
    #: The approval-bound attempt identity this gate evaluation is about, or
    #: None when no approved grant was selectable. It is NOT a gate condition
    #: and is never read by :meth:`gate_kwargs`; it is carried here so the
    #: identity is built ONCE, before the gate, and the marker path condition 7
    #: checks is the one that identity produced. Typed loosely because the
    #: identity class lives in the lifecycle module, which this module must not
    #: import: the dependency runs the other way.
    attempt_identity: Any = None

    def gate_kwargs(self) -> dict:
        return {
            "provider_name": self.provider_name,
            "enabled_providers": frozenset(self.enabled_providers),
            "candidate_active": self.candidate.active,
            "execution_approval_granted": self.approval.granted,
            "split_successor_active": self.split.active,
            "credential_env_var_name": self.credential_env_var_name,
            "output_destination": self.output_destination,
            "consume_marker_path": self.consume_marker_path,
            "hard_ceiling_usd": self.hard_ceiling_usd,
        }

    def resolved_states(self) -> dict:
        """Credential-blind report of the resolved inputs (no env read)."""
        return {
            "provider_enabled": self.provider_name in self.enabled_providers,
            "active_provider_candidate": self.candidate.state,
            "active_provider_candidate_detail": self.candidate.detail,
            "user_execution_approval": self.approval.state,
            "user_execution_approval_detail": self.approval.detail,
            "task_split_successor_activation": self.split.state,
            "task_split_successor_activation_detail": self.split.detail,
            "credential_env_var_name": self.credential_env_var_name,
            "credential_present": "NOT_PROBED_OUTSIDE_THE_GATE",
            "hard_cost_ceiling_usd": self.hard_ceiling_usd,
            "destination": self.output_destination or "UNSPECIFIED",
            "consume_marker_path": self.consume_marker_path,
            "attempt_id": (getattr(self.attempt_identity, "attempt_id", None)
                           if self.attempt_identity is not None
                           else "NO_APPROVED_GRANT_SELECTED"),
        }

    def evaluate(self, *, environ_reader: Optional[Callable[[str], Optional[str]]] = None
                 ) -> Mapping[str, Any]:
        """Evaluate all seven conditions. Raises ``ProviderExecutionError``."""
        return assert_execution_permitted(**self.gate_kwargs(),
                                          environ_reader=environ_reader)
