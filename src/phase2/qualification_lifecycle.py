"""Attempt lifecycle, once-only consume, and generation-seed contract for the
provider-qualification path (R22-5B-EXEC-1).

WHAT WAS REPRODUCED BEFORE THIS MODULE WAS WRITTEN (Section 3)
==============================================================

* No production consume-marker WRITER was reachable on the provider path:
  the seven-condition gate CHECKED the marker's existence
  (``provider_execution_contract`` condition 7) and nothing wrote it. The
  only writer in the repository was the predecessor's
  ``preflight_runtime_ledger.consume`` — a different contract chain.
* The durable budget ledger existed, but no run-lifecycle row with the
  predecessor guarantees (named states, once-only consume, once-only finish,
  crash-preserved terminal state, exact linkage) existed on this path.
* No generation-seed identity was bound anywhere end to end: zero seed
  fields in the providers package, the transports, the entrypoint, or the
  task7 qualification contract.

LIFECYCLE STATES
================

``PREPARED → CONSUMED → FINISHED_PASS | FINISHED_FAIL``

The journal is APPEND-ONLY JSONL created with ``O_EXCL`` (a second prepare of
the same attempt identity is a typed denial, never a merge). The consume
marker is written with ``O_EXCL`` at EXACTLY the path the execution gate's
condition 7 checks (``provider_execution_contract.consume_marker_path_for``),
so a consumed identity is denied at the NEXT gate evaluation structurally —
the writer and the checker share one path by construction.

The marker IS the spend (the predecessor's discipline,
``preflight_runtime_ledger.py``): everything that can refuse must refuse
BEFORE the marker exists. A crash after the marker is TERMINAL AND
PRESERVED: the journal keeps whatever states were reached, ``state()``
reports the marker, and no code path deletes either file. A handled
execution failure still finishes honestly with ``FINISHED_FAIL`` — a failed
result is a result.

GENERATION-SEED CONTRACT (order Section 4.4)
============================================

The provider profile is INSPECTED before deciding whether the provider
request supports a seed field; nothing is guessed:

* the profile declares ``provider_seed_supported: true`` AND names
  ``generation_seed_parameter`` → the seed is PASSED and recorded;
* the profile declares ``provider_seed_supported: false``, or declares
  nothing (the current ratified profile registry declares nothing) → typed
  ``PROVIDER_SEED_UNSUPPORTED``, or a fail-closed refusal when the caller's
  contract requires provider-side seed support.

``determinism_claimed`` is ALWAYS False: RD-P0-03 records provider
determinism as best-effort and never assumed, and a locally recorded seed
that the provider ignores is NEVER written down as determinism.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple

__all__ = [
    "LIFECYCLE_SCHEMA",
    "LIFECYCLE_STATES",
    "PROVIDER_SEED_BOUND",
    "PROVIDER_SEED_UNSUPPORTED",
    "SEED_SUPPORT_DECLARED_SUPPORTED",
    "SEED_SUPPORT_DECLARED_UNSUPPORTED",
    "SEED_SUPPORT_UNDECLARED",
    "LifecycleError",
    "DuplicateAttemptDenied",
    "ConsumeDenied",
    "LifecycleOrderViolation",
    "SeedContractViolation",
    "ProviderSeedUnsupported",
    "GenerationSeedBinding",
    "provider_seed_support",
    "resolve_generation_seed_binding",
    "AttemptIdentity",
    "AttemptLifecycle",
    # -- Option-D approval-bound attempt identity (R22-5E) ------------------
    "EXECUTION_APPROVAL_SCHEMA_V2",
    "APPROVAL_GRANT_SCHEMA_FAMILY",
    "APPROVAL_GRANT_SCHEMA_MAJOR",
    "APPROVAL_GRANT_PAYLOAD_KEYS",
    "APPROVAL_DOCUMENT_ROOT_KEYS",
    "ATTEMPT_RUNTIME_BINDING_KEYS",
    "ApprovalSchemaViolation",
    "ApprovalBindingViolation",
    "LegacySpentAttemptUnacknowledged",
    "AllApprovedAttemptsSpent",
    "ThreeKeyBindingViolation",
    "ApprovalGrant",
    "AttemptScopedPaths",
    "attempt_identity_from_approval",
    "attempt_scoped_paths",
    "load_execution_approval_v2",
    "select_approved_grant",
    "AllExactCellGrantsSpent",
    "legacy_consume_marker_path_for",
]

LIFECYCLE_SCHEMA = "mhguard-provider-qualification-lifecycle-v1"
LIFECYCLE_STATES = ("PREPARED", "CONSUMED", "FINISHED_PASS", "FINISHED_FAIL")

PROVIDER_SEED_BOUND = "PROVIDER_SEED_BOUND"
PROVIDER_SEED_UNSUPPORTED = "PROVIDER_SEED_UNSUPPORTED"

SEED_SUPPORT_DECLARED_SUPPORTED = "DECLARED_SUPPORTED"
SEED_SUPPORT_DECLARED_UNSUPPORTED = "DECLARED_UNSUPPORTED"
SEED_SUPPORT_UNDECLARED = "UNDECLARED"

# ---------------------------------------------------------------------------
# Option-D: the approval-bound attempt identity (R22-5E)
#
# NOTHING BELOW IS ARM-SPECIFIC, AND THAT IS A REQUIREMENT, NOT A STYLE.
# The candidate, the cell, the task, the split identity and the grant LIST all
# arrive as validated contract inputs. No cell name, task id, candidate digest,
# attempt count or topology constant is declared here, so a future arm reuses
# this identity/lifecycle/marker machinery unchanged by supplying different
# contract inputs. A qualification entrypoint is a thin ADAPTER over this
# module -- it supplies the contract inputs and reimplements none of the
# identity, lifecycle or marker logic -- and this module names no entrypoint,
# so it cannot acquire a preferred one.
# ---------------------------------------------------------------------------

#: The successor approval schema. The predecessor string
#: ``mhguard-provider-execution-approval-v1`` and its reader are preserved
#: EXACTLY (design 5.3): a successor is added BESIDE its predecessor, dispatched
#: by the ``schema`` string, and an unknown schema is a typed fail-closed
#: refusal rather than a guess. This is the standing lesson from resolver v2's
#: ``eighteenth_failure``, the role-1 verifier's line 442 and conformance
#: v1:334 -- the predecessor's bytes are never edited.
EXECUTION_APPROVAL_SCHEMA_V2 = "mhguard-provider-execution-approval-v2"

APPROVAL_GRANT_SCHEMA_FAMILY = "mhguard-provider-attempt-approval-grant"
APPROVAL_GRANT_SCHEMA_MAJOR = 1

#: The canonical grant payload: an explicit CLOSED ALLOW-LIST of exactly eight
#: keys (design 2.2). An allow-list and NOT a deny-list, deliberately: a
#: deny-list cannot exclude a field that does not exist yet, so a future writer
#: adding a ``digest`` key would silently create the self-reference design 2.4
#: forbids. EXCLUDED by construction: every prose field, every credential, every
#: ambient/ALLOW_ value, every output path, every wall-clock read, the repo
#: root, the cost envelope, ``legacy_spent_attempts`` and any attempt_id.
APPROVAL_GRANT_PAYLOAD_KEYS = (
    "schema_family",
    "schema_major",
    "candidate_identity_sha256",
    "cell",
    "attempt_ordinal",
    "approval_id",
    "granted_at_commit",
    "disposition",
)

#: The approval document's declared ROOT keys. The root is the authority
#: surface, so an unknown key there is REFUSED; unknown keys at GRANT level are
#: recorded and ignored, because prose is allowed there and is never hashed
#: (design 3.4).
APPROVAL_DOCUMENT_ROOT_KEYS = frozenset({
    "schema", "approved", "candidate_identity_sha256", "cell",
    "approved_attempts", "legacy_spent_attempts", "narrative",
})

#: The SEVEN identity inputs the approval document cannot supply. They are
#: INJECTED by the caller and never defaulted here: defaulting them would make
#: this module arm-specific, and a caller that forgot to inject would silently
#: receive a valid-looking identity.
ATTEMPT_RUNTIME_BINDING_KEYS = (
    "task_id",
    "entrypoint",
    "protocol",
    "split_authority_digest_sha256",
    "generation_seed",
    "finalization_contract_version",
    "finalization_schema_sha256",
)


class LifecycleError(Exception):
    """Base of the fail-closed family. Never raised directly."""

    signal = "QUALIFICATION_LIFECYCLE_ERROR"


class DuplicateAttemptDenied(LifecycleError):
    signal = "DUPLICATE_ATTEMPT_DENIED"


class ConsumeDenied(LifecycleError):
    signal = "CONSUME_DENIED"


class LifecycleOrderViolation(LifecycleError):
    signal = "LIFECYCLE_ORDER_VIOLATION"


class SeedContractViolation(LifecycleError):
    signal = "GENERATION_SEED_CONTRACT_VIOLATION"


class ProviderSeedUnsupported(SeedContractViolation):
    signal = PROVIDER_SEED_UNSUPPORTED


class ApprovalSchemaViolation(LifecycleError):
    """The approval document is not a structurally valid v2 authority."""

    signal = "APPROVAL_SCHEMA_VIOLATION"


class ApprovalBindingViolation(LifecycleError):
    """The grant does not bind the candidate/cell it is being used against."""

    signal = "APPROVAL_BINDING_VIOLATION"


class LegacySpentAttemptUnacknowledged(LifecycleError):
    """An undiscriminated predecessor marker exists and is not acknowledged.

    THE MOST DANGEROUS FAILURE MODE IN THIS REBUILD, so it is fail-closed and
    total. Without reconciliation the successor computes a FRESH path for the
    predecessor ordinal, finds no marker there, and re-runs an attempt that is
    already spent. The acknowledgement also cannot be quietly dropped to free
    an ordinal, because dropping it refuses EVERYTHING.
    """

    signal = "LEGACY_SPENT_ATTEMPT_UNACKNOWLEDGED"


class AllApprovedAttemptsSpent(LifecycleError):
    """Every approved grant is spent. ``len(approved_attempts)`` IS the cap and
    there is no code path that manufactures an N+1-th grant."""

    signal = "ALL_APPROVED_ATTEMPTS_SPENT"


class ThreeKeyBindingViolation(LifecycleError):
    """A journal or marker path is not scoped to this attempt identity.

    Converts "the three surfaces agree" from a convention a future editor could
    break into a fail-closed runtime check.
    """

    signal = "THREE_KEY_BINDING_VIOLATION"


# ---------------------------------------------------------------------------
# Generation-seed contract
# ---------------------------------------------------------------------------

def provider_seed_support(profile: Any) -> Tuple[str, Optional[str]]:
    """Inspect the validated profile. Returns ``(support, parameter_name)``.

    Nothing is guessed: support exists ONLY when the profile explicitly
    declares ``provider_seed_supported: true`` and names a non-empty
    ``generation_seed_parameter``. An explicit false is DECLARED_UNSUPPORTED;
    silence is UNDECLARED. A true declaration with no parameter name is a
    contract violation, not a guess.
    """
    raw = getattr(profile, "raw", None)
    if not isinstance(raw, Mapping):
        raise SeedContractViolation(
            "profile carries no raw mapping to inspect; seed support cannot "
            "be decided and is never guessed")
    declared = raw.get("provider_seed_supported")
    name = raw.get("generation_seed_parameter")
    if declared is True:
        if not isinstance(name, str) or not name:
            raise SeedContractViolation(
                "profile declares provider_seed_supported: true but names no "
                "generation_seed_parameter; a supported seed with no request "
                "field cannot be passed and is refused")
        return SEED_SUPPORT_DECLARED_SUPPORTED, name
    if declared is False:
        return SEED_SUPPORT_DECLARED_UNSUPPORTED, None
    if declared is None:
        return SEED_SUPPORT_UNDECLARED, None
    raise SeedContractViolation(
        f"provider_seed_supported must be true, false or absent; got "
        f"{declared!r}")


@dataclass(frozen=True)
class GenerationSeedBinding:
    """The recorded seed identity of ONE attempt.

    ``determinism_claimed`` is pinned False and there is no constructor path
    that sets it True: recording a seed binds pairing IDENTITY (which runs
    are the same cell), never provider determinism.
    """

    seed_value: int
    support: str
    status: str
    provider_parameter_name: Optional[str]
    provider_seed_passed: bool
    determinism_claimed: bool = field(default=False)
    local_seed_recorded_for_pairing_identity_only: bool = field(default=True)

    def __post_init__(self) -> None:
        if self.determinism_claimed is not False:
            raise SeedContractViolation(
                "determinism_claimed must be False: a seed is a pairing "
                "identity, never a determinism claim (RD-P0-03)")
        if self.provider_seed_passed and self.status != PROVIDER_SEED_BOUND:
            raise SeedContractViolation(
                "provider_seed_passed requires status PROVIDER_SEED_BOUND")
        if not self.provider_seed_passed and self.status == PROVIDER_SEED_BOUND:
            raise SeedContractViolation(
                "status PROVIDER_SEED_BOUND requires provider_seed_passed")

    def provider_parameters(self) -> Mapping[str, int]:
        """Request-payload fields this binding contributes. Empty when the
        provider does not support a seed — an ignored field is never sent."""
        if self.provider_seed_passed and self.provider_parameter_name:
            return {self.provider_parameter_name: self.seed_value}
        return {}

    def to_record(self) -> dict:
        return {
            "seed_value": self.seed_value,
            "support": self.support,
            "status": self.status,
            "provider_parameter_name": self.provider_parameter_name,
            "provider_seed_passed": self.provider_seed_passed,
            "determinism_claimed": False,
            "local_seed_recorded_for_pairing_identity_only": True,
        }


def resolve_generation_seed_binding(
        profile: Any, seed_value: int, *,
        contract_requires_provider_seed: bool) -> GenerationSeedBinding:
    """Decide the seed binding from the INSPECTED profile. Fail closed."""
    if isinstance(seed_value, bool) or not isinstance(seed_value, int) \
            or seed_value < 0:
        raise SeedContractViolation(
            f"seed_value must be a non-negative int, got {seed_value!r}")
    support, name = provider_seed_support(profile)
    if support == SEED_SUPPORT_DECLARED_SUPPORTED:
        return GenerationSeedBinding(
            seed_value=seed_value, support=support,
            status=PROVIDER_SEED_BOUND, provider_parameter_name=name,
            provider_seed_passed=True)
    if contract_requires_provider_seed:
        raise ProviderSeedUnsupported(
            f"the contract requires provider-side seed support and the "
            f"profile declares {support}; refused BEFORE any dispatch. A "
            "local seed the provider ignores is never recorded as "
            "determinism")
    return GenerationSeedBinding(
        seed_value=seed_value, support=support,
        status=PROVIDER_SEED_UNSUPPORTED, provider_parameter_name=None,
        provider_seed_passed=False)


# ---------------------------------------------------------------------------
# Attempt identity
# ---------------------------------------------------------------------------

def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


# ---------------------------------------------------------------------------
# Part A -- the approval canonical payload
# ---------------------------------------------------------------------------

def _execution_contract():
    """The provider execution contract module, imported lazily, dual-mode.

    Lazy and dual-mode on purpose. This module is imported FLAT
    (``import qualification_lifecycle``) by the entrypoint and the tests, and as
    ``src.phase2.qualification_lifecycle`` elsewhere; a module-level import of
    either style alone would break the other, and an import-time dependency
    would change this module's load behaviour, which candidate verifiers
    measure. There is no cycle: the contract module imports nothing from here.

    Going through it rather than re-deriving the path here is what makes design
    4.1's guarantee mechanical: the gate's CHECKER and the lifecycle's WRITER
    share ONE function, not two implementations of one convention.
    """
    try:
        from . import provider_execution_contract as pec
    except ImportError:  # flat import style
        import provider_execution_contract as pec  # type: ignore
    return pec


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _is_hex40(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 40
            and all(c in "0123456789abcdef" for c in value))


def _is_int(value: Any) -> bool:
    """A real int. ``bool`` is an ``int`` subclass and is NOT accepted: True
    would canonicalise to ``true`` and silently produce a different digest from
    the ``1`` a reader would assume."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class ApprovalGrant:
    """ONE approved attempt, as the user wrote it, reduced to its authority.

    The fields are EXACTLY the eight scalars of design 2.2 and nothing else.
    There is deliberately no ``discriminator``/``digest``/``signature`` field to
    exclude, because none exists -- which is clause 1 of the proof that no
    digest can contain itself.
    """

    candidate_identity_sha256: str
    cell: str
    attempt_ordinal: int
    approval_id: str
    granted_at_commit: str
    disposition: str
    schema_family: str = APPROVAL_GRANT_SCHEMA_FAMILY
    schema_major: int = APPROVAL_GRANT_SCHEMA_MAJOR

    def __post_init__(self) -> None:
        if self.schema_family != APPROVAL_GRANT_SCHEMA_FAMILY:
            raise ApprovalSchemaViolation(
                f"grant schema_family {self.schema_family!r} != "
                f"{APPROVAL_GRANT_SCHEMA_FAMILY!r}; a foreign family must never "
                "reuse this family's digests")
        if self.schema_major != APPROVAL_GRANT_SCHEMA_MAJOR:
            raise ApprovalSchemaViolation(
                f"grant schema_major {self.schema_major!r} is not the "
                f"implemented major {APPROVAL_GRANT_SCHEMA_MAJOR}; an unknown "
                "major FAILS CLOSED and is never guessed")
        if not _is_sha256(self.candidate_identity_sha256):
            raise ApprovalSchemaViolation(
                "grant candidate_identity_sha256 must be 64 lowercase hex")
        if not isinstance(self.cell, str) or not self.cell:
            raise ApprovalSchemaViolation("grant cell must be a non-empty str")
        if not _is_int(self.attempt_ordinal) or self.attempt_ordinal < 1:
            raise ApprovalSchemaViolation(
                f"grant attempt_ordinal must be an int >= 1, got "
                f"{self.attempt_ordinal!r}")
        if not isinstance(self.approval_id, str) or not self.approval_id:
            raise ApprovalSchemaViolation(
                "grant approval_id must be a non-empty str")
        if not _is_hex40(self.granted_at_commit):
            raise ApprovalSchemaViolation(
                "grant granted_at_commit must be 40 lowercase hex")
        if not isinstance(self.disposition, str) or not self.disposition:
            raise ApprovalSchemaViolation(
                "grant disposition must be a non-empty str")

    # -- the canonical payload ----------------------------------------------
    def canonical_payload(self) -> dict:
        """The CLOSED allow-list payload. Never calls :attr:`discriminator`."""
        values = {
            "schema_family": self.schema_family,
            "schema_major": self.schema_major,
            "candidate_identity_sha256": self.candidate_identity_sha256,
            "cell": self.cell,
            "attempt_ordinal": self.attempt_ordinal,
            "approval_id": self.approval_id,
            "granted_at_commit": self.granted_at_commit,
            "disposition": self.disposition,
        }
        return {key: values[key] for key in APPROVAL_GRANT_PAYLOAD_KEYS}

    @property
    def discriminator(self) -> str:
        """sha256 of the canonical payload, full 64 hex, NEVER truncated.

        A REPORTING value. It is a ``@property`` and not a dataclass field, so
        no future ``dataclasses.asdict``-style refactor can pull it into its own
        payload, and it is NOT what keys the journal or the marker -- the
        identity is. No digest is an input to any other digest in this chain.
        """
        return hashlib.sha256(
            _canonical(self.canonical_payload()).encode("utf-8")).hexdigest()

    # -- construction from the authority document ---------------------------
    @classmethod
    def from_document(cls, document: Mapping[str, Any], *, attempt_ordinal: int,
                      active_candidate_identity_sha256: Optional[str] = None
                      ) -> "ApprovalGrant":
        """Build ONE grant from a v2 approval document.

        DISCLOSED: design 6's API table does not list ``from_document``. It is
        an ADDITION, not a contradiction -- it is not a field and enters no
        digest -- and it is the surface the EXPECTED-RED tests bind.

        Deliberately does NOT enforce the document-level structural rules of
        design 3.4 (ordinal contiguity, approval_id uniqueness, commit
        ancestry). Those belong to the READER and the SELECTOR, which see the
        whole document; enforcing them here would make a single-grant lookup
        refuse a document it has no mandate to judge.
        """
        if not isinstance(document, Mapping):
            raise ApprovalSchemaViolation(
                "approval document must be a JSON object")
        schema = document.get("schema")
        if schema != EXECUTION_APPROVAL_SCHEMA_V2:
            raise ApprovalSchemaViolation(
                f"approval schema {schema!r} != {EXECUTION_APPROVAL_SCHEMA_V2!r}; "
                "an unknown schema FAILS CLOSED and is never guessed")
        if document.get("approved") is not True:
            raise ApprovalSchemaViolation("approved is not exactly true")
        candidate = document.get("candidate_identity_sha256")
        if not _is_sha256(candidate):
            raise ApprovalSchemaViolation(
                "document candidate_identity_sha256 must be 64 lowercase hex")
        if (active_candidate_identity_sha256 is not None
                and candidate != active_candidate_identity_sha256):
            raise ApprovalBindingViolation(
                f"the approval document is bound to candidate "
                f"{candidate[:16]}... but the ACTIVE candidate is "
                f"{str(active_candidate_identity_sha256)[:16]}...; an approval "
                "is never silently rebound to a different candidate")
        cell = document.get("cell")
        if not isinstance(cell, str) or not cell:
            raise ApprovalSchemaViolation("document cell must be a non-empty str")
        grants = document.get("approved_attempts")
        if not isinstance(grants, list) or not grants:
            raise ApprovalSchemaViolation(
                "approved_attempts must be a non-empty list of grants")
        if not _is_int(attempt_ordinal):
            raise ApprovalSchemaViolation(
                f"attempt_ordinal must be an int, got {attempt_ordinal!r}")
        matches = [g for g in grants if isinstance(g, Mapping)
                   and g.get("attempt_ordinal") == attempt_ordinal
                   and _is_int(g.get("attempt_ordinal"))]
        if len(matches) != 1:
            raise ApprovalSchemaViolation(
                f"the document declares {len(matches)} grants with "
                f"attempt_ordinal {attempt_ordinal!r}; exactly one is required")
        grant = matches[0]
        return cls(
            candidate_identity_sha256=candidate,
            cell=cell,
            attempt_ordinal=grant.get("attempt_ordinal"),
            approval_id=grant.get("approval_id"),
            granted_at_commit=grant.get("granted_at_commit"),
            disposition=grant.get("disposition"))


@dataclass(frozen=True)
class AttemptIdentity:
    """The immutable identity of ONE qualification attempt.

    Deterministic function of its fields; carries no credential, no wall
    clock and no output path (where results land is linkage, not identity).

    ``approval_binding`` is REQUIRED and has no default. Before R22-5E the nine
    fields below carried no approval id, no attempt ordinal and no nonce, so two
    separately approved attempts under identical conditions computed a
    BYTE-IDENTICAL ``attempt_id`` and collided on both the journal and the
    marker (L-REBUILD-SCOPE-THREE-KEYS-NOT-TWO-01). Binding the approved grant's
    canonical PAYLOAD -- never its digest -- makes ``attempt_id`` discriminating,
    and ``attempt_id`` is then the sole key of both surfaces. A default here
    would be fail-open: a caller that omitted the grant would silently get the
    old colliding identity back.
    """

    candidate_identity_sha256: str
    cell: str
    task_id: int
    entrypoint: str
    protocol: str
    split_authority_digest_sha256: str
    generation_seed: GenerationSeedBinding
    finalization_contract_version: str
    finalization_schema_sha256: str
    approval_binding: Any

    def approval_payload(self) -> dict:
        """The approved grant's canonical payload, normalised.

        Accepts an :class:`ApprovalGrant` or an already-canonical payload
        mapping; anything else is refused. A payload mapping is checked against
        the CLOSED allow-list, so a caller cannot smuggle an extra key -- for
        instance a digest -- into the identity's inputs.
        """
        binding = self.approval_binding
        if isinstance(binding, ApprovalGrant):
            return binding.canonical_payload()
        if isinstance(binding, Mapping):
            if tuple(sorted(binding)) != tuple(sorted(APPROVAL_GRANT_PAYLOAD_KEYS)):
                raise ApprovalBindingViolation(
                    f"approval_binding keys {tuple(sorted(binding))} are not the "
                    f"closed allow-list "
                    f"{tuple(sorted(APPROVAL_GRANT_PAYLOAD_KEYS))}")
            return {key: binding[key] for key in APPROVAL_GRANT_PAYLOAD_KEYS}
        raise ApprovalBindingViolation(
            f"approval_binding must be an ApprovalGrant or its canonical "
            f"payload mapping, got {type(binding).__name__}; an attempt "
            "identity is never formed without the approved grant that "
            "authorises it")

    def to_record(self) -> dict:
        return {
            "candidate_identity_sha256": self.candidate_identity_sha256,
            "cell": self.cell,
            "task_id": self.task_id,
            "entrypoint": self.entrypoint,
            "protocol": self.protocol,
            "split_authority_digest_sha256":
                self.split_authority_digest_sha256,
            "generation_seed": self.generation_seed.to_record(),
            "finalization_contract_version": self.finalization_contract_version,
            "finalization_schema_sha256": self.finalization_schema_sha256,
            # The PAYLOAD, never the discriminator: ``attempt_id`` is a digest
            # over CONTENT, never a digest over another digest.
            "approval_binding": self.approval_payload(),
        }

    @property
    def attempt_id(self) -> str:
        return hashlib.sha256(_canonical(self.to_record()).encode()).hexdigest()


@dataclass(frozen=True)
class AttemptScopedPaths:
    """The two attempt-scoped surfaces and the value that keys them both."""

    journal_path: Path
    consume_marker_path: Path
    attempt_id: str


def attempt_identity_from_approval(
        document: Mapping[str, Any], *,
        runtime: Mapping[str, Any],
        attempt_ordinal: Optional[int] = None,
        grant: Optional[ApprovalGrant] = None,
        active_candidate_identity_sha256: Optional[str] = None,
        identity_cls: type = AttemptIdentity,
        **identity_extensions: Any) -> AttemptIdentity:
    """Build the attempt identity for ONE approved grant.

    ``runtime`` is REQUIRED and carries exactly
    :data:`ATTEMPT_RUNTIME_BINDING_KEYS` -- the seven identity inputs the
    approval document cannot supply. It is injected rather than resolved here,
    because resolving it would mean declaring a per-cell table inside this
    module and that would make the common execution base arm-specific.

    ``identity_cls`` and ``identity_extensions`` exist because the PRODUCTION
    identity is a SUBCLASS: the entrypoint's ``ActiveSplitAttemptIdentity`` adds
    one further REQUIRED field naming the ACTIVE split chain that condition 3
    resolved through (L-CL117-THREE-KEYS-NODE-PARENTHETICAL-IMPRECISE-01). The
    base class alone is not the production identity, and ``attempt_id`` must
    cover the subclass field, so the subclass is constructed HERE rather than
    reconstructed by the caller.
    """
    if grant is None:
        if attempt_ordinal is None:
            raise ApprovalSchemaViolation(
                "either grant or attempt_ordinal must be given")
        grant = ApprovalGrant.from_document(
            document, attempt_ordinal=attempt_ordinal,
            active_candidate_identity_sha256=active_candidate_identity_sha256)
    if not isinstance(runtime, Mapping):
        raise ApprovalSchemaViolation(
            f"runtime must be a mapping of {list(ATTEMPT_RUNTIME_BINDING_KEYS)}, "
            f"got {type(runtime).__name__}")
    missing = [k for k in ATTEMPT_RUNTIME_BINDING_KEYS if k not in runtime]
    extra = [k for k in runtime if k not in ATTEMPT_RUNTIME_BINDING_KEYS]
    if missing or extra:
        raise ApprovalSchemaViolation(
            f"runtime binding is not exact: missing {missing}, unexpected "
            f"{extra}. The seven inputs are a closed set so an ambient value "
            "cannot enter the identity through it")
    return identity_cls(
        candidate_identity_sha256=grant.candidate_identity_sha256,
        cell=grant.cell,
        approval_binding=grant,
        **dict(runtime),
        **identity_extensions)


def attempt_scoped_paths(repo_root: Any, identity: AttemptIdentity
                         ) -> AttemptScopedPaths:
    """The ONE place ``attempt_id`` enters a path (design 4.1).

    The marker comes from the execution contract's own
    ``consume_marker_path_for`` -- the very function gate condition 7 checks --
    so the writer and the checker cannot drift apart; the journal is derived
    beside it from the same value. One derivation, so the three keys
    L-REBUILD-SCOPE-THREE-KEYS-NOT-TWO-01 names cannot disagree.
    """
    attempt_id = identity.attempt_id
    marker = _execution_contract().consume_marker_path_for(
        repo_root, identity.candidate_identity_sha256,
        cell=identity.cell, attempt_id=attempt_id)
    return AttemptScopedPaths(
        journal_path=marker.parent / f"LIFECYCLE.{identity.cell}.{attempt_id}.jsonl",
        consume_marker_path=marker,
        attempt_id=attempt_id)


def legacy_consume_marker_path_for(repo_root: Any, identity_sha256: Any, *,
                                   cell: str) -> Path:
    """The PREDECESSOR, undiscriminated marker path. Read-only, never written.

    Re-exported from the execution contract so a reader of this module sees the
    predecessor surface next to the successor one. Declared by the successor
    contract itself and named by the approval document's
    ``legacy_spent_attempts`` block, which is why conditioning on it honours
    D-VERIFIER-NO-EXISTENCE-CONDITION-ON-UNBOUND-FILES-01 rather than skirting
    it: the file is bound by both the checker and the authority.
    """
    return _execution_contract().legacy_consume_marker_path_for(
        repo_root, identity_sha256, cell=cell)


# ---------------------------------------------------------------------------
# Part B -- structural validation, legacy reconciliation, selection
# ---------------------------------------------------------------------------

def validate_execution_approval_v2(
        document: Mapping[str, Any], *,
        active_candidate_identity_sha256: Optional[str] = None,
        cell: Optional[str] = None) -> dict:
    """Design 3.4, fail-closed, BEFORE any side effect.

    Returns the measured shape. Raises only :class:`ApprovalSchemaViolation` or
    :class:`ApprovalBindingViolation`.
    """
    if not isinstance(document, Mapping):
        raise ApprovalSchemaViolation("approval document must be a JSON object")
    unknown_root = sorted(set(document) - APPROVAL_DOCUMENT_ROOT_KEYS)
    if unknown_root:
        raise ApprovalSchemaViolation(
            f"unknown key(s) {unknown_root} at the document ROOT. The root is "
            "the authority surface, so an unknown key there is refused; prose "
            "belongs inside a grant or the narrative block, where it is never "
            "hashed")
    if document.get("schema") != EXECUTION_APPROVAL_SCHEMA_V2:
        raise ApprovalSchemaViolation(
            f"approval schema {document.get('schema')!r} != "
            f"{EXECUTION_APPROVAL_SCHEMA_V2!r}; an unknown schema FAILS CLOSED")
    if document.get("approved") is not True:
        raise ApprovalSchemaViolation("approved is not exactly true")
    candidate = document.get("candidate_identity_sha256")
    if not _is_sha256(candidate):
        raise ApprovalSchemaViolation(
            "document candidate_identity_sha256 must be 64 lowercase hex")
    if (active_candidate_identity_sha256 is not None
            and candidate != active_candidate_identity_sha256):
        raise ApprovalBindingViolation(
            f"the approval document is bound to candidate {candidate[:16]}... "
            f"but the ACTIVE candidate is "
            f"{str(active_candidate_identity_sha256)[:16]}...")
    doc_cell = document.get("cell")
    if not isinstance(doc_cell, str) or not doc_cell:
        raise ApprovalSchemaViolation("document cell must be a non-empty str")
    if cell is not None and doc_cell != cell:
        raise ApprovalBindingViolation(
            f"the approval document is bound to cell {doc_cell!r}, not {cell!r}")

    grants = document.get("approved_attempts")
    if not isinstance(grants, list) or not grants:
        raise ApprovalSchemaViolation(
            "approved_attempts must be a non-empty list of grants")
    ordinals, approval_ids = [], []
    for index, raw in enumerate(grants):
        if not isinstance(raw, Mapping):
            raise ApprovalSchemaViolation(
                f"approved_attempts[{index}] is not an object")
        # Building it validates every payload input and its type. Unknown keys
        # at GRANT level are deliberately NOT refused: prose is allowed there
        # and never enters the payload.
        grant = ApprovalGrant.from_document(
            document, attempt_ordinal=raw.get("attempt_ordinal")
            if _is_int(raw.get("attempt_ordinal")) else -1)
        ordinals.append(grant.attempt_ordinal)
        approval_ids.append(grant.approval_id)
    if sorted(ordinals) != list(range(1, len(ordinals) + 1)):
        raise ApprovalSchemaViolation(
            f"attempt_ordinal values {sorted(ordinals)} are not unique and "
            f"contiguous from 1. A gap would let an operator RESERVE an ordinal "
            "the user never granted")
    if len(set(approval_ids)) != len(approval_ids):
        raise ApprovalSchemaViolation(
            "approval_id values are not unique within the document")

    legacy = document.get("legacy_spent_attempts", [])
    if not isinstance(legacy, list):
        raise ApprovalSchemaViolation(
            "legacy_spent_attempts must be a list when present")
    legacy_ordinals = []
    for index, raw in enumerate(legacy):
        if not isinstance(raw, Mapping):
            raise ApprovalSchemaViolation(
                f"legacy_spent_attempts[{index}] is not an object")
        ordinal = raw.get("attempt_ordinal")
        if not _is_int(ordinal) or ordinal < 1:
            raise ApprovalSchemaViolation(
                f"legacy_spent_attempts[{index}].attempt_ordinal must be an "
                f"int >= 1, got {ordinal!r}")
        if not isinstance(raw.get("legacy_marker_basename"), str) \
                or not raw.get("legacy_marker_basename"):
            raise ApprovalSchemaViolation(
                f"legacy_spent_attempts[{index}].legacy_marker_basename must "
                "be a non-empty str")
        if not _is_sha256(raw.get("spent_attempt_id")):
            raise ApprovalSchemaViolation(
                f"legacy_spent_attempts[{index}].spent_attempt_id must be 64 "
                "lowercase hex")
        legacy_ordinals.append(ordinal)
    if sorted(legacy_ordinals) != list(range(1, len(legacy_ordinals) + 1)):
        raise ApprovalSchemaViolation(
            f"acknowledged legacy ordinals {sorted(legacy_ordinals)} must be "
            "exactly {1..k} contiguous from 1: an undiscriminated attempt "
            "necessarily precedes every discriminated one")
    if legacy_ordinals and max(legacy_ordinals) > max(ordinals):
        raise ApprovalSchemaViolation(
            f"legacy ordinal {max(legacy_ordinals)} exceeds the approved list "
            f"length {max(ordinals)}; a spent attempt outside the granted list "
            "cannot be acknowledged")
    return {"candidate_identity_sha256": candidate, "cell": doc_cell,
            "attempt_ordinals": sorted(ordinals),
            "acknowledged_legacy_ordinals": sorted(legacy_ordinals),
            "n_approved_attempts": len(ordinals),
            "legacy_spent_attempts": list(legacy)}


def load_execution_approval_v2(repo_root: Any, identity_sha256: Any, *,
                               cell: str,
                               verify_commit_ancestry: bool = True) -> dict:
    """Read + strictly validate the v2 approval document at its ONE slot.

    Strict JSON (duplicate keys and trailing content refused) via the execution
    contract's own reader, then design 3.4. ``verify_commit_ancestry`` checks
    that every ``granted_at_commit`` is a real commit and an ancestor of HEAD;
    it is skipped only when the caller is not operating on a git worktree.
    """
    pec = _execution_contract()
    path = (Path(repo_root) / pec.LOCAL_STATE_ROOT_REL / str(identity_sha256)
            / pec.EXECUTION_APPROVAL_FILENAME)
    if not path.is_file():
        raise ApprovalSchemaViolation(
            f"no execution approval record at {path}")
    document = pec._strict_read_json(path)
    if document is None:
        raise ApprovalSchemaViolation(
            f"{path} is not strict JSON (duplicate keys or trailing content)")
    measured = validate_execution_approval_v2(
        document, active_candidate_identity_sha256=identity_sha256, cell=cell)
    # The ancestry outcome is always REPORTED, never silently assumed. A caller
    # operating on a tree that is not a git worktree cannot verify it, and that
    # fact travels with the result instead of disappearing. It opens no new
    # exposure: pointing this contract at a non-repository tree is already the
    # named, forbidden, governance-controlled --repo-root evasion, which defeats
    # the marker itself long before it reaches an ancestry check
    # (L-OPTION-D-REPO-ROOT-REDIRECTION-NOT-TECHNICALLY-PREVENTED-01).
    if not verify_commit_ancestry:
        ancestry = "NOT_REQUESTED"
    elif (Path(repo_root) / ".git").exists():
        _assert_granted_commits_are_ancestors(repo_root, document)
        ancestry = "VERIFIED_ANCESTOR_OF_HEAD"
    else:
        ancestry = "UNVERIFIABLE_NOT_A_GIT_WORKTREE"
    return {"document": document, "measured": measured, "path": path,
            "commit_ancestry": ancestry}


def _assert_granted_commits_are_ancestors(repo_root: Any,
                                          document: Mapping[str, Any]) -> None:
    """Every ``granted_at_commit`` must be a real commit and an ancestor of
    HEAD: the user approved against a tree state that actually happened."""
    import subprocess  # local: this module must not import it at load time
    for grant in document.get("approved_attempts", []):
        commit = grant.get("granted_at_commit")
        probe = subprocess.run(
            ["git", "-C", str(repo_root), "merge-base", "--is-ancestor",
             str(commit), "HEAD"], capture_output=True, text=True)
        if probe.returncode != 0:
            raise ApprovalSchemaViolation(
                f"granted_at_commit {commit!r} is not a commit reachable from "
                "HEAD; an approval cannot be granted against a tree state that "
                "does not exist in this history")


def _grant_for_ordinal(document: Mapping[str, Any],
                       ordinal: int) -> Optional[Mapping[str, Any]]:
    """The raw grant object for one ordinal, or None. Reader only."""
    for raw in (document.get("approved_attempts") or []):
        if isinstance(raw, Mapping) and raw.get("attempt_ordinal") == ordinal:
            return raw
    return None


def _planned_cells_identical(a: Mapping[str, Any],
                             b: Mapping[str, Any]) -> bool:
    """EXACT equality over the closed 15-key set: same keys, same values, same
    types. Deliberately not recursive, not partial and not coercing -- 1 and
    True are different, and "16" is not 16."""
    if tuple(sorted(a)) != tuple(sorted(P3_PLANNED_CELL_KEYS)):
        return False
    if tuple(sorted(b)) != tuple(sorted(P3_PLANNED_CELL_KEYS)):
        return False
    for key in P3_PLANNED_CELL_KEYS:
        if a[key] != b[key] or type(a[key]) is not type(b[key]):
            return False
    return True


class AllExactCellGrantsSpent(ApprovalBindingViolation):
    """Every grant for THIS cell is already spent."""
    signal = "P3_EXACT_CELL_GRANTS_SPENT"


def select_approved_grant(document: Mapping[str, Any], *, repo_root: Any,
                          runtime: Mapping[str, Any],
                          active_candidate_identity_sha256: Optional[str] = None,
                          identity_cls: type = AttemptIdentity,
                          planned_cell: Optional[Mapping[str, Any]] = None,
                          **identity_extensions: Any) -> ApprovalGrant:
    """Design 3.6 selection, with design 4.4 legacy reconciliation FIRST.

    Deterministic, operator-choice-free and monotone: the LOWEST-ORDINAL grant
    whose discriminated marker does not exist. The caller cannot choose which
    grant runs, so a freshly invented ``approval_id`` buys nothing; only a new
    ordinal appended by the USER does, and that is a visible edit to a
    reviewable authority document.

    ``runtime`` is REQUIRED and is passed straight through to the identity
    factory, so the marker paths probed here are BYTE-IDENTICAL to the ones the
    caller's own identity will produce -- including for a subclass identity,
    which is why ``identity_cls`` and ``identity_extensions`` are threaded too.
    """
    measured = validate_execution_approval_v2(
        document,
        active_candidate_identity_sha256=active_candidate_identity_sha256)
    candidate = measured["candidate_identity_sha256"]
    cell = measured["cell"]
    acknowledged = set(measured["acknowledged_legacy_ordinals"])

    # -- design 4.4: reconcile the predecessor surface BEFORE selecting ------
    legacy_marker = legacy_consume_marker_path_for(
        repo_root, candidate, cell=cell)
    legacy_exists = legacy_marker.exists()
    for entry in measured["legacy_spent_attempts"]:
        basename = entry.get("legacy_marker_basename")
        if basename != legacy_marker.name:
            raise ApprovalSchemaViolation(
                f"legacy_marker_basename {basename!r} is not this contract's "
                f"predecessor marker name {legacy_marker.name!r}")
        if not legacy_exists:
            raise ApprovalSchemaViolation(
                f"the document acknowledges a spent legacy attempt at "
                f"{legacy_marker}, which does NOT exist. A document may not "
                "invent a spent attempt to burn an ordinal")
    if legacy_exists and not acknowledged:
        raise LegacySpentAttemptUnacknowledged(
            f"the predecessor consume marker {legacy_marker} exists and is not "
            "acknowledged in legacy_spent_attempts. Refusing the WHOLE attempt: "
            "without this reconciliation the successor would compute a fresh "
            "path for the predecessor ordinal, find no marker, and re-run an "
            "attempt that is already spent. The acknowledgement cannot be "
            "dropped to free an ordinal, because dropping it refuses everything")

    # -- EXACT-CELL FILTER FIRST, then lowest-ordinal unspent ---------------
    #
    # THE DEFECT THIS CLOSES. "Spent" is decided by a consume-marker path
    # derived from the attempt identity, and that identity carries the CELL'S
    # OWN task_id. A grant issued for task 16 therefore has no marker under a
    # task-21 runtime and looks unspent, so a multi-task batch crossing into
    # task 21 selected ordinal 1 -- a task-16 grant -- and the exact-cell gate
    # refused it after the row had already been prepared. Filtering to the
    # grants that authorise THIS cell before asking about spend removes the
    # confusion at its source instead of catching it downstream.
    #
    # ``planned_cell`` is OPTIONAL and defaults to None, so a P0 / PRE-E0
    # approval -- which carries no ``p3_planned_cell`` at all -- takes the
    # unchanged single-task path below.
    ordinals = list(measured["attempt_ordinals"])
    if planned_cell is not None:
        exact = []
        for ordinal in ordinals:
            grant_cell = (_grant_for_ordinal(document, ordinal) or {}).get(
                P3_PLANNED_CELL_KEY)
            if not isinstance(grant_cell, Mapping):
                continue
            if _planned_cells_identical(grant_cell, planned_cell):
                exact.append(ordinal)
        if not exact:
            # THE REVIEWED VOCABULARY, NOT A NEW ONE. "No grant authorises
            # this cell" and "the grant names a different cell" are the same
            # operator fact seen from the two ends, and the repository already
            # names both: a grant that carries no cell at all is
            # P3_GRANT_NOT_CELL_BOUND, and one that carries a different cell
            # is P3_GRANT_WRONG_CELL. Selecting earlier must not rename the
            # refusal a reviewed test and a receipt already depend on.
            any_cell_bound = any(
                isinstance((_grant_for_ordinal(document, o) or {}).get(
                    P3_PLANNED_CELL_KEY), Mapping)
                for o in ordinals)
            detail = (f"no approved grant authorises this scientific cell "
                      f"(cell_id {str(planned_cell.get('cell_id'))[:16]}..., "
                      f"task {planned_cell.get('task_id')}); a grant issued "
                      "for another cell is never a substitute")
            if not any_cell_bound:
                raise P3GrantNotCellBound(detail)
            raise P3GrantWrongCell(detail)
        ordinals = exact

    selectable = []
    for ordinal in ordinals:
        if ordinal in acknowledged:
            continue          # spent before discrimination existed, forever
        identity = attempt_identity_from_approval(
            document, attempt_ordinal=ordinal, runtime=runtime,
            active_candidate_identity_sha256=active_candidate_identity_sha256,
            identity_cls=identity_cls, **identity_extensions)
        if attempt_scoped_paths(repo_root, identity).consume_marker_path.exists():
            continue          # spent; no code path ever deletes a marker
        selectable.append(ordinal)
    if not selectable and planned_cell is not None:
        raise AllExactCellGrantsSpent(
            f"all {len(ordinals)} grant(s) for this scientific cell "
            f"(cell_id {str(planned_cell.get('cell_id'))[:16]}..., task "
            f"{planned_cell.get('task_id')}) are spent; a further attempt "
            "requires the USER to append a further grant for THIS cell")
    if not selectable:
        raise AllApprovedAttemptsSpent(
            f"all {measured['n_approved_attempts']} approved attempt(s) for "
            f"cell {cell!r} are spent (acknowledged legacy: "
            f"{sorted(acknowledged)}). len(approved_attempts) IS the cap and no "
            "code path manufactures an N+1-th grant; a further attempt requires "
            "the USER to append a further grant to the approval document")
    return ApprovalGrant.from_document(
        document, attempt_ordinal=min(selectable),
        active_candidate_identity_sha256=active_candidate_identity_sha256)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

class AttemptLifecycle:
    """Append-only lifecycle journal + once-only consume marker.

    ``consume_marker_path`` MUST be the exact path the execution gate checks
    (``provider_execution_contract.consume_marker_path_for``): the writer and
    the gate's checker share one path, so a spent identity denies at the next
    gate evaluation without any additional bookkeeping.
    """

    def __init__(self, state_dir: Any, identity: AttemptIdentity, *,
                 consume_marker_path: Any,
                 clock: Optional[Callable[[], str]] = None) -> None:
        self.state_dir = Path(state_dir)
        self.identity = identity
        self.consume_marker_path = Path(consume_marker_path)
        self._clock = clock or (lambda: time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        attempt_id = identity.attempt_id
        self.journal_path = (
            self.state_dir / f"LIFECYCLE.{identity.cell}.{attempt_id}.jsonl")
        # DESIGN 4.2 -- the three-key binding is ENFORCED, not assumed. Before
        # R22-5E this constructor accepted ANY injected marker path, so "the
        # writer and the gate's checker share one path" was a convention a
        # future edit could silently break. It is now a fail-closed runtime
        # check, and it fires before every side effect.
        if attempt_id not in self.consume_marker_path.name:
            raise ThreeKeyBindingViolation(
                f"the injected consume-marker path "
                f"{self.consume_marker_path.name!r} is not scoped to this "
                f"attempt identity ({attempt_id[:16]}...). The gate's checker "
                "and this writer must share ONE path by construction, so a "
                "marker keyed on anything else would let a spent attempt pass "
                "condition 7")
        if attempt_id not in self.journal_path.name:  # pragma: no cover
            raise ThreeKeyBindingViolation(
                f"the lifecycle journal {self.journal_path.name!r} is not "
                f"scoped to this attempt identity ({attempt_id[:16]}...)")

    # -- journal primitives -------------------------------------------------
    def _append(self, record: Mapping[str, Any]) -> None:
        with open(self.journal_path, "a", encoding="utf-8") as handle:
            handle.write(_canonical(dict(record)) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _events(self) -> list:
        if not self.journal_path.is_file():
            return []
        events = []
        for line in self.journal_path.read_text("utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events

    def state(self) -> str:
        """Measured state. A marker with an incomplete journal is reported as
        the marker (the marker IS the spend), never silently downgraded."""
        events = self._events()
        journal_state = events[-1]["state"] if events else "ABSENT"
        if self.consume_marker_path.exists() and journal_state == "PREPARED":
            return "CONSUMED_MARKER_PRESENT_JOURNAL_INCOMPLETE"
        return journal_state

    # -- transitions ---------------------------------------------------------
    def prepare(self, linkage: Mapping[str, Any]) -> dict:
        """Create the lifecycle row. O_EXCL: a duplicate attempt is denied."""
        if self.consume_marker_path.exists():
            raise DuplicateAttemptDenied(
                f"consume marker {self.consume_marker_path} exists: this "
                "execution identity was already spent and is never reusable")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        record = {"schema": LIFECYCLE_SCHEMA, "event": "prepared",
                  "state": "PREPARED", "at": self._clock(),
                  "attempt_id": self.identity.attempt_id,
                  "identity": self.identity.to_record(),
                  "linkage": dict(linkage)}
        try:
            fd = os.open(str(self.journal_path),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise DuplicateAttemptDenied(
                f"lifecycle journal {self.journal_path} exists: a previous "
                "attempt with this identity is on record and its state is "
                "preserved, never merged over") from exc
        try:
            os.write(fd, (_canonical(record) + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return record

    def consume(self) -> dict:
        """Spend the attempt EXACTLY ONCE, immediately before first dispatch.

        Every refusal here happens BEFORE the marker exists; the O_EXCL
        marker write is the spend itself and makes the winner unambiguous
        under concurrency. There is no automatic retry.
        """
        state = self.state()
        if state != "PREPARED":
            raise ConsumeDenied(
                f"consume requires lifecycle state PREPARED, measured "
                f"{state!r}; an unprepared or already-spent attempt is never "
                "consumed")
        self.consume_marker_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": LIFECYCLE_SCHEMA, "event": "consumed",
                   "attempt_id": self.identity.attempt_id,
                   "cell": self.identity.cell, "at": self._clock()}
        try:
            fd = os.open(str(self.consume_marker_path),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise ConsumeDenied(
                f"consume marker {self.consume_marker_path} already exists; "
                "the attempt is spent and no automatic retry exists") from exc
        try:
            os.write(fd, (_canonical(payload) + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        record = dict(payload)
        record["state"] = "CONSUMED"
        self._append(record)
        return record

    def finish(self, verdict: str, linkage: Mapping[str, Any]) -> dict:
        """Close the attempt once, honestly. FAIL is a first-class outcome."""
        if verdict not in ("PASS", "FAIL"):
            raise LifecycleOrderViolation(
                f"finish verdict must be PASS or FAIL, got {verdict!r}")
        state = self.state()
        if state != "CONSUMED":
            raise LifecycleOrderViolation(
                f"finish requires lifecycle state CONSUMED, measured "
                f"{state!r}: finish before consume is impossible, and a "
                "finished attempt is finished once")
        record = {"schema": LIFECYCLE_SCHEMA, "event": "finished",
                  "state": f"FINISHED_{verdict}", "at": self._clock(),
                  "attempt_id": self.identity.attempt_id,
                  "linkage": dict(linkage)}
        self._append(record)
        return record


# ==========================================================================
# P3 EXACT-CELL GRANT BINDING
# ==========================================================================
#
# WHY THIS IS A SEPARATE OBJECT AND NOT A NINTH GRANT FIELD.
#
# ``ApprovalGrant``'s canonical payload is a CLOSED eight-scalar allow-list,
# and its digest is the discriminator that keys every consume marker written
# so far. Adding a coordinate to it would change the discriminator of every
# historical P0 / PRE-E0 grant, i.e. it would silently re-point markers that
# already exist. So the P0 / PRE-E0 grant, its payload, its digest and its
# identity are BYTE-UNCHANGED here, and the P3 exact-cell coordinates live in
# their own immutable binding that is BOUND TO the attempt identity rather
# than mixed into it.
#
# The binding is read by THIS module -- the real approval-document reader --
# from the SAME grant entry the selector chose. Nothing downstream may
# synthesise it from a manifest: a planned cell that the user did not write
# into the approval document is not an approval.

#: The grant-level extension key a P3 approval carries. Absent on every
#: historical P0 / PRE-E0 grant, which is exactly why they keep working.
P3_PLANNED_CELL_KEY = "p3_planned_cell"

P3_CELL_BINDING_SCHEMA_FAMILY = "mhguard-p3-grant-cell-binding"
P3_CELL_BINDING_SCHEMA_MAJOR = 1

#: The CLOSED set of scientific coordinates a P3 grant must name. Every one of
#: them changes which episode was authorised, so every one of them is in the
#: binding and none of them may be omitted or added.
P3_PLANNED_CELL_KEYS = (
    "stage",
    "structural_environment_id",
    "topology_id",
    "rc_arm",
    "environment_manifest_sha256",
    "condition_id",
    "task_id",
    "schedule_seed",
    "role_node_assignment_id",
    "replication_block_id",
    "stochastic_draw_index",
    "attack_instance_id",
    "oracle_target_canonical_slot",
    "replacement_ordinal",
    "cell_id",
)


class P3GrantNotCellBound(ApprovalSchemaViolation):
    """The selected grant names no exact scientific cell.

    An attempt ordinal that happens to be free is a COINCIDENCE, not an
    authorisation to run a particular episode."""

    signal = "P3_GRANT_NOT_CELL_BOUND"


class P3GrantWrongCell(ApprovalBindingViolation):
    """The selected grant authorises a different scientific cell."""

    signal = "P3_GRANT_WRONG_CELL"


@dataclass(frozen=True)
class P3GrantCellBinding:
    """The exact scientific cell ONE P3 grant authorises, bound to ONE attempt.

    Immutable, closed-key, canonicalised by the same rule as the grant payload.
    ``attempt_id`` is carried so the binding cannot be lifted off one attempt
    and re-used on another; the digest therefore answers "which cell did the
    user authorise, for which attempt", which is the whole question.
    """

    attempt_id: str
    planned_cell: Mapping[str, Any]
    schema_family: str = P3_CELL_BINDING_SCHEMA_FAMILY
    schema_major: int = P3_CELL_BINDING_SCHEMA_MAJOR

    def __post_init__(self) -> None:
        if self.schema_family != P3_CELL_BINDING_SCHEMA_FAMILY:
            raise ApprovalSchemaViolation(
                f"binding schema_family {self.schema_family!r} != "
                f"{P3_CELL_BINDING_SCHEMA_FAMILY!r}")
        if self.schema_major != P3_CELL_BINDING_SCHEMA_MAJOR:
            raise ApprovalSchemaViolation(
                f"binding schema_major {self.schema_major!r} is not the "
                f"implemented major {P3_CELL_BINDING_SCHEMA_MAJOR}; an unknown "
                "major FAILS CLOSED and is never guessed")
        if not isinstance(self.attempt_id, str) or not self.attempt_id:
            raise ApprovalSchemaViolation("binding attempt_id must be non-empty")
        if not isinstance(self.planned_cell, Mapping):
            raise P3GrantNotCellBound(
                f"grant {P3_PLANNED_CELL_KEY!r} must be a JSON object")
        got = tuple(sorted(self.planned_cell))
        want = tuple(sorted(P3_PLANNED_CELL_KEYS))
        if got != want:
            missing = sorted(set(want) - set(got))
            extra = sorted(set(got) - set(want))
            raise P3GrantNotCellBound(
                f"grant {P3_PLANNED_CELL_KEY!r} must declare EXACTLY "
                f"{want}; missing {missing}, unexpected {extra}")
        object.__setattr__(self, "planned_cell",
                           {k: self.planned_cell[k] for k in P3_PLANNED_CELL_KEYS})

    def canonical_payload(self) -> dict:
        return {
            "schema_family": self.schema_family,
            "schema_major": self.schema_major,
            "attempt_id": self.attempt_id,
            "planned_cell": dict(self.planned_cell),
        }

    @property
    def binding_sha256(self) -> str:
        """sha256 of the canonical payload. A REPORTING value, like the
        grant's discriminator: it is an input to no other digest."""
        return hashlib.sha256(
            _canonical(self.canonical_payload()).encode("utf-8")).hexdigest()

    @classmethod
    def from_document(cls, document: Mapping[str, Any], *, attempt_ordinal: int,
                      attempt_id: str) -> "P3GrantCellBinding":
        """Read the binding from the REAL approval document.

        Same grant-selection rule as :meth:`ApprovalGrant.from_document`, so
        the binding always describes the grant the selector actually chose."""
        if not isinstance(document, Mapping):
            raise ApprovalSchemaViolation(
                "approval document must be a JSON object")
        grants = document.get("approved_attempts")
        if not isinstance(grants, list) or not grants:
            raise ApprovalSchemaViolation(
                "approved_attempts must be a non-empty list of grants")
        matches = [g for g in grants if isinstance(g, Mapping)
                   and g.get("attempt_ordinal") == attempt_ordinal
                   and _is_int(g.get("attempt_ordinal"))]
        if len(matches) != 1:
            raise ApprovalSchemaViolation(
                f"the document declares {len(matches)} grants with "
                f"attempt_ordinal {attempt_ordinal!r}; exactly one is required")
        grant = matches[0]
        if P3_PLANNED_CELL_KEY not in grant:
            raise P3GrantNotCellBound(
                f"grant ordinal {attempt_ordinal} declares no "
                f"{P3_PLANNED_CELL_KEY!r}; a P3 episode is never run against a "
                "grant that does not name its exact scientific cell")
        return cls(attempt_id=str(attempt_id),
                   planned_cell=grant[P3_PLANNED_CELL_KEY])

    def assert_authorises(self, planned: Mapping[str, Any]) -> None:
        """Refuse unless the grant names EXACTLY this planned cell.

        Raises before any side effect. The comparison is over the closed key
        set, value by value, with no coercion: ``"16"`` is not ``16``."""
        if not isinstance(planned, Mapping):
            raise P3GrantWrongCell("the planned cell must be a mapping")
        mismatch = {}
        for key in P3_PLANNED_CELL_KEYS:
            got, want = self.planned_cell.get(key), planned.get(key)
            if got != want or type(got) is not type(want):
                mismatch[key] = (got, want)
        if mismatch:
            raise P3GrantWrongCell(
                "the approved grant authorises a DIFFERENT scientific cell; "
                f"mismatching coordinates {sorted(mismatch)} "
                f"(grant -> planned: "
                f"{ {k: mismatch[k] for k in sorted(mismatch)} })")


def p3_grant_cell_binding(document: Mapping[str, Any], *, grant: ApprovalGrant,
                          attempt_id: str) -> "P3GrantCellBinding":
    """The ONE public entry point: the real reader, for the chosen grant."""
    return P3GrantCellBinding.from_document(
        document, attempt_ordinal=grant.attempt_ordinal, attempt_id=attempt_id)
