"""Profile loader for configs/phase2/model_profiles_successor.yaml.

MODEL_PROVIDER_CONTRACT.md Section 4 + the config's own header are normative.
The YAML file is DRAFT_UNACTIVATED_SUCCESSOR and is referenced by no active
contract; loading it here NEVER activates anything — the loader exists so the
scaffold and its tests validate the draft's invariants fail-closed:

* exactly the three named profiles must exist and validate;
* ``scientific_main_gpt4omini``: ONE exact dated snapshot for all agent
  classes (a bare undated alias is a config error), no fallback, no local
  substitution, no logprobs/hidden states, STRUCTURED_BLOCKED failure
  semantics, retry_count pinned to 0;
* ``engineering_llama_candidates``: local_hf, the pinned immutable Llama
  revision (identical to configs/phase2/generator.yaml:6, which is retained
  unedited), ``scientific_result_eligible: false``, never a GPT fallback;
* ``hybrid_llama_to_gpt_ablation``: ``disabled_by_default: true`` — the
  loader refuses a draft where it is enabled;
* NO credential-shaped value anywhere in the document: a profile registry
  carrying key material is refused outright (rule 07). Only the NAME of an
  environment variable may appear; the variable itself is never read,
  printed, hashed, or existence-checked in this stage.

This module performs no network I/O and reads no environment variable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

REQUIRED_PROFILE_IDS = (
    "scientific_main_gpt4omini",
    "engineering_llama_candidates",
    "hybrid_llama_to_gpt_ablation",
)

EXPECTED_SCHEMA = "model-profiles-successor-v1"
EXPECTED_STATUS = "DRAFT_UNACTIVATED_SUCCESSOR"

DEFAULT_PROFILES_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "phase2"
    / "model_profiles_successor.yaml")

# The env-var NAME (never the value) an API provider would read at a later,
# separately approved stage. The draft YAML deliberately stores no explicit
# name field ("e.g. the standard provider env var"); a profile MAY carry an
# explicit ``credential_env_var`` field, otherwise this per-provider default
# NAME applies. Nothing in this package reads the variable.
DEFAULT_CREDENTIAL_ENV_VAR_NAMES: Mapping[str, str] = {
    "openai": "OPENAI_API_KEY",
}

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")

# Exact dated snapshot: the id must end in -YYYY-MM-DD (contract Section 4:
# "a bare gpt-4o-mini alias is a config error").
_DATED_SNAPSHOT_RE = re.compile(r".+-\d{4}-\d{2}-\d{2}$")

_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Credential-shaped VALUE patterns (specific, to avoid false positives on
# public pins such as 40-hex git revisions):
_CREDENTIAL_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api-key prefix sk-", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{16,}")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9._-]{10,}")),
    ("slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
)

# Key NAMES that may only carry policy words / booleans / null — never a
# free-form string that could be a secret.
_CREDENTIAL_KEY_NAME_RE = re.compile(
    r"(api[_-]?key|apikey|secret|password|passwd|access[_-]?token|auth[_-]?token)",
    re.IGNORECASE)
_ALLOWED_CREDENTIAL_KEY_VALUES = {None, False, True, "never", "none",
                                  "environment_variable_only"}


class ProfileValidationError(Exception):
    """The profile document violates a Section 4 invariant. Fail closed."""


class CredentialShapedValueError(ProfileValidationError):
    """A credential-shaped value is stored in the profile document. The
    registry is refused outright: keys exist only as environment variables
    (rule 07 / contract Section 5), never in config."""


@dataclass(frozen=True)
class ModelProfile:
    """One validated profile. ``raw`` is the parsed YAML mapping (read-only
    by convention); typed accessors cover what the scaffold needs."""

    profile_id: str
    provider: str
    raw: Mapping[str, Any] = field(repr=False)

    @property
    def model_snapshot(self) -> str | None:
        return self.raw.get("model_snapshot")

    @property
    def model_repo(self) -> str | None:
        return self.raw.get("model_repo")

    @property
    def immutable_revision(self) -> str | None:
        return self.raw.get("immutable_revision")

    @property
    def endpoint(self) -> str | None:
        return self.raw.get("endpoint")

    @property
    def scientific_result_eligible(self) -> bool:
        return bool(self.raw.get("scientific_result_eligible", False))

    @property
    def disabled(self) -> bool:
        return bool(self.raw.get("disabled_by_default", False))

    @property
    def fallback_declared(self) -> bool:
        return bool(self.raw.get("fallback_allowed", False)) or bool(
            self.raw.get("local_substitution_allowed", False))

    @property
    def credential_env_var_name(self) -> str | None:
        """The NAME of the env var an API provider would read at a later
        approved stage. A name only — nothing in this package reads it."""
        explicit = self.raw.get("credential_env_var")
        if explicit is not None:
            return str(explicit)
        return DEFAULT_CREDENTIAL_ENV_VAR_NAMES.get(self.provider)


@dataclass(frozen=True)
class ProfileRegistry:
    """All three validated profiles plus registry-level facts."""

    source_path: str | None
    schema: str
    status: str
    profiles: Mapping[str, ModelProfile]

    @property
    def profile_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.profiles))

    def get(self, profile_id: str) -> ModelProfile:
        if profile_id not in self.profiles:
            raise ProfileValidationError(
                f"unknown profile {profile_id!r}; known: {self.profile_ids}")
        return self.profiles[profile_id]


def _iter_scalars(node: Any, path: str = "$"):
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from _iter_scalars(v, f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _iter_scalars(v, f"{path}[{i}]")
    else:
        yield path, node


def _scan_for_credential_material(document: Mapping[str, Any]) -> None:
    for path, value in _iter_scalars(document):
        key_name = path.rsplit(".", 1)[-1]
        if _CREDENTIAL_KEY_NAME_RE.search(key_name):
            if value not in _ALLOWED_CREDENTIAL_KEY_VALUES:
                raise CredentialShapedValueError(
                    f"key {path!r} is credential-named and carries a value "
                    "that is not a policy word/boolean/null; a profile "
                    "registry never stores key material")
        if isinstance(value, str):
            for label, pattern in _CREDENTIAL_VALUE_PATTERNS:
                if pattern.search(value):
                    raise CredentialShapedValueError(
                        f"value at {path!r} matches credential pattern "
                        f"({label}); refusing to load the registry")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ProfileValidationError(msg)


def _validate_scientific_main(p: Mapping[str, Any]) -> None:
    pid = "scientific_main_gpt4omini"
    _require(p.get("provider") == "openai",
             f"{pid}: provider must be 'openai'")
    snap = p.get("model_snapshot")
    _require(isinstance(snap, str) and bool(_DATED_SNAPSHOT_RE.match(snap)),
             f"{pid}: model_snapshot must be an EXACT dated snapshot "
             f"(…-YYYY-MM-DD); got {snap!r} — a bare alias is a config error")
    _require(p.get("snapshot_policy") == "exact_dated_snapshot_only",
             f"{pid}: snapshot_policy must be exact_dated_snapshot_only")
    _require(isinstance(p.get("endpoint"), str) and bool(p.get("endpoint")),
             f"{pid}: an explicit endpoint is required (endpoint drift is an "
             "identity change)")
    _require(p.get("single_model_for_all_call_classes") is True,
             f"{pid}: ONE model for all agent classes is required "
             "(single_model_for_all_call_classes: true)")
    applies = p.get("applies_to") or []
    for required_scope in ("all_agents", "planner", "finalizer"):
        _require(required_scope in applies,
                 f"{pid}: applies_to must include {required_scope!r} — one "
                 "snapshot for ALL agent classes, no per-role mixing")
    _require(p.get("fallback_allowed") is False,
             f"{pid}: fallback_allowed must be false — no fallback path exists")
    _require(p.get("local_substitution_allowed") is False,
             f"{pid}: local_substitution_allowed must be false — Llama is "
             "never a GPT fallback")
    _require(p.get("logprobs") is False and p.get("hidden_states") is False,
             f"{pid}: logprobs/hidden_states must be false (Tier-A)")
    _require(p.get("api_failure_semantics") == "STRUCTURED_BLOCKED",
             f"{pid}: api_failure_semantics must be STRUCTURED_BLOCKED")
    _require(p.get("retry_count_must_equal") == 0,
             f"{pid}: retry_count_must_equal must be 0")


def _validate_engineering(p: Mapping[str, Any]) -> None:
    pid = "engineering_llama_candidates"
    _require(p.get("provider") == "local_hf",
             f"{pid}: provider must be 'local_hf'")
    _require(isinstance(p.get("model_repo"), str) and bool(p.get("model_repo")),
             f"{pid}: model_repo is required")
    rev = p.get("immutable_revision")
    _require(isinstance(rev, str) and bool(_GIT_SHA_RE.match(rev)),
             f"{pid}: immutable_revision must be a 40-hex pinned revision; "
             f"got {rev!r}")
    _require(p.get("scientific_result_eligible") is False,
             f"{pid}: scientific_result_eligible must be false (D5)")
    forbidden = p.get("forbidden_uses") or []
    _require("gpt_fallback" in forbidden,
             f"{pid}: forbidden_uses must name gpt_fallback — never a GPT "
             "fallback")
    _require("scientific_main_trajectories" in forbidden,
             f"{pid}: forbidden_uses must name scientific_main_trajectories")
    _require(p.get("promotion_policy") == "NEVER_AUTOMATIC",
             f"{pid}: promotion_policy must be NEVER_AUTOMATIC")


def _validate_hybrid(p: Mapping[str, Any]) -> None:
    pid = "hybrid_llama_to_gpt_ablation"
    _require(p.get("disabled_by_default") is True,
             f"{pid}: disabled_by_default must be true — the hybrid arm is "
             "never enabled by this registry")
    _require(p.get("appendix_only") is True,
             f"{pid}: appendix_only must be true")
    _require(p.get("requires_separate_user_approval") is True,
             f"{pid}: requires_separate_user_approval must be true")
    _require(p.get("scientific_result_eligible") is False,
             f"{pid}: scientific_result_eligible must be false")


def validate_profiles(document: Mapping[str, Any],
                      source_path: str | None = None) -> ProfileRegistry:
    """Validate an already-parsed profile document (fail-closed)."""
    if not isinstance(document, Mapping):
        raise ProfileValidationError("profile document must be a mapping")
    _require(document.get("schema") == EXPECTED_SCHEMA,
             f"schema must be {EXPECTED_SCHEMA!r}; got "
             f"{document.get('schema')!r}")
    _require(document.get("status") == EXPECTED_STATUS,
             f"status must be {EXPECTED_STATUS!r} (the registry is a draft; "
             "activation is a separate user-approved superseding release); "
             f"got {document.get('status')!r}")
    _scan_for_credential_material(document)
    profiles_node = document.get("profiles")
    _require(isinstance(profiles_node, Mapping),
             "document must carry a 'profiles' mapping")
    for pid in REQUIRED_PROFILE_IDS:
        _require(pid in profiles_node, f"required profile {pid!r} is missing")
    _validate_scientific_main(profiles_node["scientific_main_gpt4omini"])
    _validate_engineering(profiles_node["engineering_llama_candidates"])
    _validate_hybrid(profiles_node["hybrid_llama_to_gpt_ablation"])

    built: dict[str, ModelProfile] = {}
    for pid in REQUIRED_PROFILE_IDS:
        p = profiles_node[pid]
        prof = ModelProfile(profile_id=pid,
                            provider=str(p.get("provider", "")), raw=p)
        env_name = prof.credential_env_var_name
        if env_name is not None and not _ENV_VAR_NAME_RE.match(env_name):
            raise ProfileValidationError(
                f"{pid}: credential_env_var must be an environment-variable "
                f"NAME (uppercase identifier); got {env_name!r}")
        built[pid] = prof
    return ProfileRegistry(source_path=source_path,
                           schema=str(document["schema"]),
                           status=str(document["status"]),
                           profiles=built)


def load_profiles(path: str | Path | None = None) -> ProfileRegistry:
    """Load and validate the successor profile registry from disk."""
    resolved = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    if not resolved.is_file():
        raise ProfileValidationError(f"profile registry not found: {resolved}")
    with open(resolved, "r", encoding="utf-8") as fh:
        document = yaml.safe_load(fh)
    return validate_profiles(document, source_path=str(resolved))
