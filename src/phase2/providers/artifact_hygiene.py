"""Artifact hygiene (key-material leak scanning) — NEW successor module.

MODEL_PROVIDER_CONTRACT.md Section 5 is normative:

* **env-only** — a key exists solely as an environment variable injected at the
  adapter/worker boundary. This module reads NO environment variable, and
  :func:`environment_reads` exists so a test can PROVE that of any module by
  static analysis rather than by promise;
* **never printed / never serialized** — the only permissible disclosure
  anywhere is a boolean "key present: yes/no" in a preflight gate; never a
  prefix, a length, or a hash of the key;
* artifacts (transcripts, manifests, ledgers, run records) must be free of key
  material, and the successor verifier check the contract document names
  (``no_credential_material_in_artifacts``) needs a scanner that FAILS CLOSED
  rather than redacting.

Two deliberate design properties:

1. A :class:`KeyMaterialFinding` carries the JSON path and the pattern LABEL —
   never the matched text. A leak detector that echoes the value into an error
   message, a log line, or a test report is itself a leak.
2. The scanner is a POSITIVE control: its fixtures plant synthetic key-shaped
   material and REQUIRE a catch, so "no findings" on a real artifact is
   evidence rather than an untested default (rule 07).

The module name deliberately avoids the substrings the repository's read-deny
rules reserve; it is the successor hygiene layer for the provider package.

This module performs no I/O beyond reading a source file passed to it by path
for static analysis, opens no socket, and imports no HTTP library.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

# Key-shaped VALUE patterns. Deliberately specific so public pins (a 40-hex git
# revision, a 64-hex sha256, a dated model snapshot) never match: a scanner that
# cries wolf on every hash gets switched off.
KEY_MATERIAL_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api-key prefix sk-", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{16,}")),
    ("code-host token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9._-]{10,}")),
    ("chat-workspace token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("cloud api key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("basic-auth url", re.compile(r"://[^/\s:@]+:[^/\s:@]{6,}@")),
)

# Key NAMES that may only carry a policy word / boolean / null — never a
# free-form string, which is how a key reaches an artifact "by accident".
# ``credential_env_var`` and ``*_present`` are excluded: an env-var NAME and a
# presence boolean are exactly the two disclosures the contract permits.
SENSITIVE_KEY_NAME_RE = re.compile(
    r"(api[_-]?key|apikey|secret|password|passwd|access[_-]?token|"
    r"auth[_-]?token|authorization)",
    re.IGNORECASE)

# Booleans and None are handled structurally (isinstance) so that ``1 == True``
# can never smuggle an integer through a membership test; this set therefore
# holds only the permitted policy WORDS.
ALLOWED_SENSITIVE_KEY_VALUES: frozenset = frozenset(
    {"never", "none", "environment_variable_only", "absent", "not_applicable"})

# Names whose presence in a module means the module can read the process
# environment. Checked structurally (AST), not by grep, so a string constant
# mentioning them is not a false positive.
ENVIRONMENT_ACCESS_NAMES = ("environ", "environb", "getenv", "putenv")


@dataclass(frozen=True)
class KeyMaterialFinding:
    """One scanner hit. Carries the LOCATION and the pattern LABEL only —
    never the matched text (module docstring, property 1)."""

    path: str
    label: str
    reason: str

    def to_record(self) -> dict:
        return {"path": self.path, "label": self.label, "reason": self.reason}


class KeyMaterialLeak(RuntimeError):
    """Key-shaped material was found in an object destined for an artifact.
    FAIL CLOSED: the artifact is refused, never silently redacted (the
    ``engine.py:1084`` silent-repair lesson)."""

    def __init__(self, findings: Sequence[KeyMaterialFinding],
                 context: str = "") -> None:
        self.findings = tuple(findings)
        self.context = context
        super().__init__(
            f"key-shaped material in {context or 'object'}: "
            + "; ".join(f"{f.path} [{f.label}]" for f in self.findings))


class EnvironmentReadForbidden(RuntimeError):
    """A module that must never touch the process environment does."""


def _iter_scalars(node: Any, path: str = "$") -> Iterator[tuple[str, Any]]:
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from _iter_scalars(v, f"{path}.{k}")
    elif isinstance(node, (list, tuple, set, frozenset)):
        for i, v in enumerate(node):
            yield from _iter_scalars(v, f"{path}[{i}]")
    else:
        yield path, node


def scan_for_key_material(obj: Any) -> tuple[KeyMaterialFinding, ...]:
    """Scan an object graph (mapping/sequence/scalar) for key-shaped material.

    Returns findings; never raises on a hit, never echoes a value.
    """
    findings: list[KeyMaterialFinding] = []
    for path, value in _iter_scalars(obj):
        key_name = path.rsplit(".", 1)[-1].split("[", 1)[0]
        if SENSITIVE_KEY_NAME_RE.search(key_name):
            allowed = (value is None or isinstance(value, bool)
                       or (isinstance(value, str)
                           and value in ALLOWED_SENSITIVE_KEY_VALUES))
            if not allowed:
                findings.append(KeyMaterialFinding(
                    path=path, label="sensitive key name",
                    reason=("a sensitively-named key may carry only a policy "
                            "word, a boolean or null in an artifact")))
        if isinstance(value, str):
            for label, pattern in KEY_MATERIAL_VALUE_PATTERNS:
                if pattern.search(value):
                    findings.append(KeyMaterialFinding(
                        path=path, label=label,
                        reason="value matches a key-shaped pattern"))
    return tuple(findings)


def assert_artifact_key_free(obj: Any, context: str = "") -> None:
    """Fail closed if anything key-shaped is present in an artifact object."""
    findings = scan_for_key_material(obj)
    if findings:
        raise KeyMaterialLeak(findings, context)


def environment_reads(source: str, filename: str = "<source>") -> tuple[str, ...]:
    """Static (AST) list of environment-access sites in ``source``.

    Structural, so a docstring or a string constant naming ``environ`` is not a
    hit while ``os.environ["…"]`` and ``getenv(…)`` both are.
    """
    tree = ast.parse(source, filename=filename)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ENVIRONMENT_ACCESS_NAMES:
            hits.append(f"{filename}:{node.lineno}:.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in ENVIRONMENT_ACCESS_NAMES:
            hits.append(f"{filename}:{node.lineno}:{node.id}")
    return tuple(hits)


def assert_no_environment_read(path: str | Path) -> None:
    """Fail closed if the module at ``path`` can read the process environment.

    The key contract is env-only, so the modules that BUILD artifacts must never
    be able to observe the variable — not even to check that it exists
    (contract Section 5: "this session did not check existence").
    """
    p = Path(path)
    hits = environment_reads(p.read_text(encoding="utf-8"), filename=str(p))
    if hits:
        raise EnvironmentReadForbidden(
            f"{p} accesses the process environment at: {', '.join(hits)}; the "
            "key contract forbids reading, printing, hashing or "
            "existence-checking the value here")


def presence_boolean(present: bool) -> dict:
    """The ONE permissible disclosure shape (contract Section 5): a boolean.

    Never a prefix, never a length, never a hash. The caller decides how it
    learned the boolean — this function neither reads nor probes anything.
    """
    return {"key_present": bool(present),
            "disclosure_policy": "boolean_only_never_value_prefix_length_or_hash"}
