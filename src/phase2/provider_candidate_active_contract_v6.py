"""MINIMAL direct-selector provider-candidate active resolver (v6).

R22-5N, under the user's shipping-structure minimisation decision and
``.claude/rules/09-minimal-validation.md``.

WHAT CHANGED, AND WHY
=====================
The predecessor runtime chain was

    selector -> release -> activation contract -> review attestation -> package

Five documents, three of which the runtime re-read on every resolution only to
re-establish facts that an independent review had already established once,
before activation. Every one of them was also a place a future candidate could
become unresolvable: the frozen v2 resolver's ``eighteenth_failure``, the role-1
verifier's line 442 and the conformance verifier's selector-must-be-ABSENT
clause were all the same defect -- a premise that a later lifecycle state makes
permanently false.

The shipping structure is now

    Builder -> INACTIVE package -> independent Verifier -> explicit user NO-RUN
    activation approval -> selector publisher (ONE file, atomic) -> this resolver

so the runtime authority is exactly: a direct selector, the package it names,
and the current source. Independent review happens ONCE, immediately before
activation, and is NOT re-litigated at run time.

THE FIVE BOUNDARIES, IN ORDER
=============================
  1. read the direct selector: strict JSON, the CLOSED seven-key document, and
     the file bytes must BE the canonical serialisation of what was read;
  2. the package root the selector names exists, and so do the four fixed
     package files;
  3. ONE candidate: the selector's identity equals the sha256 of the packaged
     inactive selector bytes, and the package manifest and the source-file
     manifest both declare that same identity (the manifest also declares the
     same package root);
  4. the selector's bound package-manifest and source-file-manifest hashes are
     recomputed from disk -- never read back from the documents that declare
     them;
  5. every ``(path, sha256_on_disk)`` row of the source-file manifest equals the
     current repository source. THIS IS THE SINGLE RUNTIME AUTHORITY for
     post-packaging source drift.

WHAT THIS RESOLVER DELIBERATELY DOES NOT DO
===========================================
  * read or require a release document, an activation contract or a review
    attestation. They are not part of the shipping structure any more; the
    historical ones are preserved as evidence and are never consulted here;
  * compare disk against the declared Git commit blob. That is the VERIFIER's
    single authority, at review time -- the only moment a dirty-tree package can
    be created, and therefore the only moment worth stopping it. Boundary 5
    still catches drift AFTER packaging;
  * re-verify the package independently. The verifier does that once;
  * consult the predecessor selector, the previously ACTIVE identity, a
    compare-and-swap predecessor binding, a fallback selector, a mock selector,
    a historical candidate, a stored PASS string or a directory listing;
  * consult the authority DAG, an ExactList, a wall clock, an mtime or a nonce.

LEGACY SELECTOR. A selector written in the predecessor schema is not parsed by a
second, compatibility parser: it fails boundary 1 and is reported as the typed
``PROVIDER_SELECTOR_LEGACY_NOT_DIRECT``. No dual runtime parser exists.

Resolvers v1-v5 are preserved byte-identical as historical source and are NOT
imported. This module imports one repository-local module, the ratified path
safety primitive, so that the safe-relative-path requirement is not reimplemented
here (D-V8-REVIEW-FOLLOWUPS-01).

Importing this module executes nothing, opens no network, reads no environment
value and no credential, and writes nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

try:  # package-relative when imported as src.phase2.*, flat when src/phase2 is on sys.path
    from . import provider_path_safety as PPS
except ImportError:  # pragma: no cover - flat import mode
    import provider_path_safety as PPS  # type: ignore

ACTIVE_RESOLVER_REL = "src/phase2/provider_candidate_active_contract_v6.py"
RESOLVER_VERSION = 6

#: The ONE activation surface. Its ABSENCE is the un-activated state, never an error.
PROVIDER_ACTIVE_SELECTOR_REL = "configs/phase2/provider_qualification_active_release.json"

SELECTOR_STATE_ABSENT = "ABSENT"
SELECTOR_STATE_PRESENT = "PRESENT"

# --- the direct selector document ------------------------------------------
DIRECT_SELECTOR_SCHEMA = "mhguard-provider-candidate-direct-selector-v1"
DIRECT_SELECTOR_STATUS = "ACTIVE_PROVIDER_CANDIDATE"

#: CLOSED key set, sorted -- the canonical serialisation sorts keys and the two
#: must not be able to disagree. Extra, missing or duplicated keys all refuse.
DIRECT_SELECTOR_KEYS: Tuple[str, ...] = (
    "candidate_identity_sha256",
    "no_run_activation_is_not_execution_approval",
    "package_manifest_sha256",
    "package_root",
    "schema",
    "source_file_manifest_sha256",
    "status",
)

# --- the package: four fixed paths, derived from package_root only ----------
INACTIVE_SELECTOR_REL = "chain/selector_candidate_inactive.json"
SOURCE_FILE_MANIFEST_REL = "source_freeze/SOURCE_FILE_MANIFEST.json"
PACKAGE_MANIFEST_REL = "PACKAGE_MANIFEST.json"
PACKAGE_MANIFEST_SIDECAR_REL = "PACKAGE_MANIFEST.sha256"
#: Order matters only for the error message; membership is what is required.
REQUIRED_PACKAGE_FILES: Tuple[str, ...] = (
    PACKAGE_MANIFEST_REL, PACKAGE_MANIFEST_SIDECAR_REL,
    INACTIVE_SELECTOR_REL, SOURCE_FILE_MANIFEST_REL,
)

CHAIN_CANONICALIZATION = "mhguard-candidate-chain-canonical-json-v1"
SIDECAR_CANONICALIZATION = "mhguard-package-manifest-sidecar-canonical-v1"
SIDECAR_LENGTH_BYTES = 88

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


# --- typed vocabulary -------------------------------------------------------
class ProviderActivationError(Exception):
    """Base. Every subclass carries the typed ``state`` and ``signal`` the
    production seam maps, so a refusal is never a bare string."""

    state = "REFUSED"
    signal = "PROVIDER_ACTIVATION_REFUSED"


class ProviderCandidateNotActivated(ProviderActivationError):
    """No selector. This is the normal un-activated state, not a defect."""

    state = "NOT_ACTIVATED"
    signal = "PROVIDER_CANDIDATE_NOT_ACTIVATED"


class ProviderSelectorRefused(ProviderActivationError):
    state = "REFUSED"
    signal = "PROVIDER_SELECTOR_REFUSED"


class ProviderSelectorLegacy(ProviderSelectorRefused):
    """A selector in the predecessor release/contract schema. Reported, never
    parsed by a compatibility path."""

    signal = "PROVIDER_SELECTOR_LEGACY_NOT_DIRECT"


class ProviderCandidatePackageRefused(ProviderActivationError):
    state = "REFUSED"
    signal = "PROVIDER_CANDIDATE_PACKAGE_REFUSED"


class ProviderCandidateSourceDrift(ProviderActivationError):
    """The packaged source-file manifest and the working tree disagree."""

    state = "REFUSED"
    signal = "PROVIDER_CANDIDATE_SOURCE_DRIFT"


class ContractPathRefused(ProviderActivationError):
    """A contract-controlled path is not a safe relative path under the
    repository. Always reported as a PATH defect, never as the caller's
    document defect."""

    state = "REFUSED"
    signal = "PROVIDER_CONTRACT_PATH_REFUSED"


@dataclass(frozen=True)
class ProviderCandidateActiveResolution:
    """Typed resolution. ``active`` is true only when boundaries 1-5 all pass."""

    active: bool
    state: str            # ACTIVE | NOT_ACTIVATED | REFUSED
    signal: str
    detail: str
    candidate_identity_sha256: Optional[str] = None
    candidate_schema_version: Optional[Any] = None
    package_root: Optional[str] = None
    source_commit: Optional[str] = None
    identities: Optional[Mapping[str, Any]] = None


# --- small pure helpers -----------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical_json_bytes(obj: Any) -> bytes:
    """``CHAIN_CANONICALIZATION``: sorted keys, indent 2, UTF-8, non-ASCII
    preserved, exactly one trailing LF."""
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def canonical_sidecar_bytes(manifest_sha256: str) -> bytes:
    """``SIDECAR_CANONICALIZATION``: ``<64 lowercase hex>``, two spaces, the
    manifest basename, one LF. Exactly 88 bytes, ASCII."""
    if not (isinstance(manifest_sha256, str) and _HEX64.match(manifest_sha256)):
        raise ValueError("the sidecar binds a lowercase sha256")
    return f"{manifest_sha256}  {PACKAGE_MANIFEST_REL}\n".encode("ascii")


def _no_dup(pairs):
    seen: Dict[str, Any] = {}
    for k, v in pairs:
        if k in seen:
            raise ValueError(f"duplicate key {k!r}")
        seen[k] = v
    return seen


def strict_read_json(path: Path, err_cls=ProviderActivationError) -> Any:
    """Strict JSON with duplicate keys refused. Never tolerant."""
    try:
        raw = Path(path).read_bytes()
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise err_cls(f"{path}: not strict JSON: {exc}") from exc


def _expect(cond: bool, err_cls, msg: str) -> None:
    if not cond:
        raise err_cls(msg)


def _safe_path(repo: Path, rel: Any, what: str) -> Path:
    """Prove ``rel`` safe under ``repo`` BEFORE any read."""
    try:
        return PPS.require_safe_relative_path(rel, Path(repo))
    except PPS.UnsafeContractPath as exc:
        raise ContractPathRefused(f"{what}: {exc}") from exc


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.match(value) is not None


# --- the direct selector document -------------------------------------------
def validate_direct_selector_fields(doc: Mapping[str, Any], err_cls,
                                    repo: Optional[Path] = None) -> None:
    """The ONE field contract of the direct selector, shared by the writer and
    the reader, so a publisher can never emit bytes this resolver would refuse.

    With ``repo`` given, ``package_root`` is additionally proven safe against
    the filesystem; without it the check is lexical only."""
    _expect(tuple(sorted(doc)) == DIRECT_SELECTOR_KEYS, err_cls,
            f"the direct selector is not the closed key set {DIRECT_SELECTOR_KEYS}; it has {tuple(sorted(doc))}")
    _expect(doc.get("schema") == DIRECT_SELECTOR_SCHEMA, err_cls,
            f"the selector schema is {doc.get('schema')!r}, not {DIRECT_SELECTOR_SCHEMA!r}")
    _expect(doc.get("status") == DIRECT_SELECTOR_STATUS, err_cls,
            f"the selector status is {doc.get('status')!r}, not {DIRECT_SELECTOR_STATUS!r}")
    for field in ("candidate_identity_sha256", "package_manifest_sha256", "source_file_manifest_sha256"):
        _expect(_hex64(doc.get(field)), err_cls, f"the selector {field} is not a lowercase sha256")
    _expect(doc.get("no_run_activation_is_not_execution_approval") is True, err_cls,
            "the selector must state, as a literal true, that a NO-RUN activation is not an execution approval")
    root = doc.get("package_root")
    if repo is None:
        try:
            PPS._lexical_check(root)
        except PPS.UnsafeContractPath as exc:
            raise err_cls(f"selector package_root: {exc}") from exc
    else:
        _safe_path(repo, root, "selector package_root")


def direct_selector_document(*, candidate_identity_sha256: str, package_root: str,
                             package_manifest_sha256: str,
                             source_file_manifest_sha256: str) -> Dict[str, Any]:
    """The CLOSED seven-field selector. It carries the candidate, the package it
    lives in and the two package hashes the resolver recomputes -- and NOTHING
    else: no timestamp, no nonce, no predecessor identity, no output path, no
    review path, no release path, no contract path and no execution approval."""
    doc = {
        "candidate_identity_sha256": candidate_identity_sha256,
        "no_run_activation_is_not_execution_approval": True,
        "package_manifest_sha256": package_manifest_sha256,
        "package_root": package_root,
        "schema": DIRECT_SELECTOR_SCHEMA,
        "source_file_manifest_sha256": source_file_manifest_sha256,
        "status": DIRECT_SELECTOR_STATUS,
    }
    validate_direct_selector_fields(doc, ValueError)
    return doc


def direct_selector_bytes(**kwargs: Any) -> bytes:
    return canonical_json_bytes(direct_selector_document(**kwargs))


def package_file_paths(repo: Path, package_root: str) -> Dict[str, Path]:
    """The four fixed package paths, derived from ``package_root`` ONLY. No
    package document is allowed to redirect the resolver to another location."""
    root = _safe_path(repo, package_root, "selector package_root")
    return {rel: _safe_path(repo, f"{package_root}/{rel}", f"package file {rel}")
            for rel in REQUIRED_PACKAGE_FILES} | {"": root}


def read_direct_selector(repo: Path) -> Dict[str, Any]:
    """BOUNDARY 1, on its own so the publisher and the tests can reuse it.

    Raises ``ProviderCandidateNotActivated`` when the selector is absent -- the
    un-activated state -- and ``ProviderSelectorRefused`` for anything else."""
    sel_path = Path(repo) / PROVIDER_ACTIVE_SELECTOR_REL
    if not sel_path.is_file():
        raise ProviderCandidateNotActivated(
            f"no provider selector at {PROVIDER_ACTIVE_SELECTOR_REL}; activation is a separate, explicitly "
            f"approved step and is never implied (no fallback selector is consulted)")
    raw = sel_path.read_bytes()
    doc = strict_read_json(sel_path, ProviderSelectorRefused)
    _expect(isinstance(doc, dict), ProviderSelectorRefused, "the selector is not a JSON object")

    schema = doc.get("schema")
    if schema != DIRECT_SELECTOR_SCHEMA:
        raise ProviderSelectorLegacy(
            f"the selector declares schema {schema!r}, not {DIRECT_SELECTOR_SCHEMA!r}; the direct-selector resolver "
            f"has no compatibility parser for a predecessor release/activation-contract selector and refuses rather "
            f"than following it")
    validate_direct_selector_fields(doc, ProviderSelectorRefused, Path(repo))
    _expect(raw == canonical_json_bytes(doc), ProviderSelectorRefused,
            "the selector bytes are not the canonical serialisation of the selector document "
            "(a re-indented, re-ordered, comment-carrying or otherwise noncanonical encoding is refused)")
    return doc


def require_active_provider_candidate(repo: Path) -> Dict[str, Any]:
    """Resolve or RAISE, through boundaries 1-5 in order."""
    repo = Path(repo)

    # --- 1. the direct selector -------------------------------------------
    selector = read_direct_selector(repo)
    identity = selector["candidate_identity_sha256"]
    package_root = selector["package_root"]

    # --- 2. the package root and the four fixed files exist ----------------
    paths = package_file_paths(repo, package_root)
    _expect(paths[""].is_dir(), ProviderCandidatePackageRefused,
            f"the selector names package root {package_root}, which is not a directory")
    missing = [rel for rel in REQUIRED_PACKAGE_FILES if not paths[rel].is_file()]
    _expect(not missing, ProviderCandidatePackageRefused,
            f"the package at {package_root} is missing required files: {sorted(missing)}")

    # --- 3. ONE candidate, agreed by the three package documents -----------
    packaged_identity = sha256_file(paths[INACTIVE_SELECTOR_REL])
    _expect(packaged_identity == identity, ProviderCandidatePackageRefused,
            f"the packaged inactive selector hashes to {packaged_identity[:16]}... but the selector activates "
            f"{identity[:16]}...; the identity IS those bytes, so this package is not that candidate")
    manifest = strict_read_json(paths[PACKAGE_MANIFEST_REL], ProviderCandidatePackageRefused)
    _expect(isinstance(manifest, dict), ProviderCandidatePackageRefused, "the package manifest is not an object")
    _expect(manifest.get("candidate_identity_sha256") == identity, ProviderCandidatePackageRefused,
            "the package manifest declares a different candidate than the selector activates")
    _expect(manifest.get("package_root") == package_root, ProviderCandidatePackageRefused,
            f"the package manifest declares package root {manifest.get('package_root')!r}, but the selector names "
            f"{package_root!r}; a package that has been moved or copied is refused")
    source_manifest = strict_read_json(paths[SOURCE_FILE_MANIFEST_REL], ProviderCandidatePackageRefused)
    _expect(isinstance(source_manifest, dict), ProviderCandidatePackageRefused,
            "the source-file manifest is not an object")
    _expect(source_manifest.get("candidate_identity_sha256") == identity, ProviderCandidatePackageRefused,
            "the source-file manifest declares a different candidate than the selector activates; a package "
            "assembled from two candidates is refused")

    # --- 4. the selector's bound hashes, recomputed from disk --------------
    #  NOTE. ``source_file_manifest_sha256`` here is the sha256 of the manifest
    #  FILE on disk. The identity payload carries a field of the same name whose
    #  value is the CONTENT-MEMBERSHIP hash of the manifest's rows. They are two
    #  different quantities and this boundary is about the file.
    got_manifest = sha256_file(paths[PACKAGE_MANIFEST_REL])
    _expect(got_manifest == selector["package_manifest_sha256"], ProviderCandidatePackageRefused,
            f"{PACKAGE_MANIFEST_REL} is {got_manifest[:16]}... but the selector binds "
            f"{selector['package_manifest_sha256'][:16]}...")
    got_source_manifest = sha256_file(paths[SOURCE_FILE_MANIFEST_REL])
    _expect(got_source_manifest == selector["source_file_manifest_sha256"], ProviderCandidatePackageRefused,
            f"{SOURCE_FILE_MANIFEST_REL} is {got_source_manifest[:16]}... but the selector binds "
            f"{selector['source_file_manifest_sha256'][:16]}...")

    # --- 5. the current source equals what the package froze ---------------
    rows = source_manifest.get("bound_paths")
    _expect(isinstance(rows, list) and bool(rows), ProviderCandidatePackageRefused,
            "the source-file manifest binds no path")
    seen = set()
    for row in rows:
        _expect(isinstance(row, Mapping), ProviderCandidatePackageRefused,
                "a source-file manifest row is not an object")
        rel = row.get("path")
        p = _safe_path(repo, rel, "source-file manifest path")
        _expect(rel not in seen, ProviderCandidatePackageRefused,
                f"the source-file manifest row {rel!r} is duplicated")
        seen.add(rel)
        _expect(_hex64(row.get("sha256_on_disk")), ProviderCandidatePackageRefused,
                f"the source-file manifest row {rel!r} binds no lowercase sha256")
        _expect(p.is_file(), ProviderCandidateSourceDrift,
                f"source bound by the package is absent on disk: {rel}")
        _expect(sha256_file(p) == row["sha256_on_disk"], ProviderCandidateSourceDrift,
                f"source bound by the package differs on disk: {rel}")

    return {
        "candidate_identity_sha256": identity,
        "candidate_schema_version": manifest.get("candidate_schema_version"),
        "package_root": package_root,
        "source_commit": manifest.get("source_commit") or source_manifest.get("source_commit"),
        "identities": {
            "package_manifest_sha256": got_manifest,
            "source_file_manifest_sha256": got_source_manifest,
            "packaged_inactive_selector_sha256": packaged_identity,
            "source_files_recomputed": len(seen),
            "resolver": ACTIVE_RESOLVER_REL,
            "resolver_version": RESOLVER_VERSION,
        },
    }


def resolve_active_provider_candidate(repo: Path) -> ProviderCandidateActiveResolution:
    """Typed, never-raising resolution. ``active`` only when 1-5 all pass."""
    try:
        r = require_active_provider_candidate(repo)
    except ProviderActivationError as exc:
        return ProviderCandidateActiveResolution(
            active=False, state=exc.state, signal=exc.signal, detail=str(exc))
    return ProviderCandidateActiveResolution(
        active=True, state="ACTIVE", signal="PROVIDER_CANDIDATE_ACTIVE",
        detail=(f"provider candidate {r['candidate_identity_sha256'][:16]} ACTIVE from package "
                f"{r['package_root']} (resolver v{RESOLVER_VERSION}, direct selector); package manifest and "
                f"source-file manifest recomputed from disk, "
                f"{r['identities']['source_files_recomputed']} source files recomputed against the package's "
                f"source-file manifest; NO-RUN selector activation only, no execution authorized"),
        candidate_identity_sha256=r["candidate_identity_sha256"],
        candidate_schema_version=r["candidate_schema_version"],
        package_root=r["package_root"], source_commit=r["source_commit"], identities=r["identities"])


__all__ = [
    "ACTIVE_RESOLVER_REL", "RESOLVER_VERSION",
    "PROVIDER_ACTIVE_SELECTOR_REL", "SELECTOR_STATE_ABSENT", "SELECTOR_STATE_PRESENT",
    "DIRECT_SELECTOR_SCHEMA", "DIRECT_SELECTOR_STATUS", "DIRECT_SELECTOR_KEYS",
    "INACTIVE_SELECTOR_REL", "SOURCE_FILE_MANIFEST_REL", "PACKAGE_MANIFEST_REL",
    "PACKAGE_MANIFEST_SIDECAR_REL", "REQUIRED_PACKAGE_FILES",
    "CHAIN_CANONICALIZATION", "SIDECAR_CANONICALIZATION", "SIDECAR_LENGTH_BYTES",
    "ProviderActivationError", "ProviderCandidateNotActivated", "ProviderSelectorRefused",
    "ProviderSelectorLegacy", "ProviderCandidatePackageRefused", "ProviderCandidateSourceDrift",
    "ContractPathRefused", "ProviderCandidateActiveResolution",
    "sha256_bytes", "sha256_file", "canonical_json_bytes", "canonical_sidecar_bytes",
    "strict_read_json", "validate_direct_selector_fields",
    "direct_selector_document", "direct_selector_bytes",
    "package_file_paths", "read_direct_selector",
    "require_active_provider_candidate", "resolve_active_provider_candidate",
]
