"""Contract-controlled path safety for the provider-candidate resolver (successor v4).

Every path a resolver consumes from a contract, freeze, manifest, closure,
attestation, test-bound authority or split-chain document is DATA chosen by the
author of that document. Resolver v3 admitted such a path after ``_rel_ok``
(a string that does not start with ``/`` or ``~`` and has no ``..`` segment),
which still admits Windows-style absolutes (``C:\\x``, ``\\\\?\\x``), backslash
separators, ``.`` segments, ``//`` doubling, trailing slashes, NUL bytes,
normalization escapes and symlink escapes, and it admits the same file twice
under two spellings.

This module refuses every such shape BEFORE any file access and returns the
one canonical absolute path under the declared root. It is pure: no write, no
environment read, no network.
"""
from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path
from typing import Iterable, List

__all__ = ["UnsafeContractPath", "DuplicateContractPath", "require_safe_relative_path", "require_unique_normalized",
           "PATH_SAFETY_VERSION"]

PATH_SAFETY_VERSION = "mhguard-contract-path-safety-v1"

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")          # C:, c:/x, C:\x
_WINDOWS_UNC_RE = re.compile(r"^(\\\\|//)")             # \\server\share, \\?\C:, //server
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class UnsafeContractPath(ValueError):
    """Typed refusal; ``code`` names the class of defect."""
    signal = "CONTRACT_PATH_UNSAFE"

    def __init__(self, code: str, rel: object, detail: str = "") -> None:
        self.code = code
        self.rel = rel
        super().__init__(f"{self.signal}[{code}]: {rel!r} {detail}".rstrip())


class DuplicateContractPath(ValueError):
    signal = "CONTRACT_PATH_DUPLICATE"

    def __init__(self, normalized: str, spellings: List[str]) -> None:
        self.normalized = normalized
        self.spellings = spellings
        super().__init__(f"{self.signal}: {normalized!r} is named more than once ({spellings})")


def _lexical_check(rel: object) -> str:
    """Purely lexical refusals (no filesystem)."""
    if not isinstance(rel, str):
        raise UnsafeContractPath("NOT_A_STRING", rel)
    if rel == "":
        raise UnsafeContractPath("EMPTY", rel)
    if _CONTROL_RE.search(rel):
        raise UnsafeContractPath("CONTROL_OR_NUL_BYTE", rel)
    if "\\" in rel:
        raise UnsafeContractPath("BACKSLASH_SEPARATOR", rel)
    if rel.startswith("/"):
        raise UnsafeContractPath("ABSOLUTE_POSIX", rel)
    if _WINDOWS_UNC_RE.match(rel):
        raise UnsafeContractPath("ABSOLUTE_WINDOWS_UNC", rel)
    if _WINDOWS_DRIVE_RE.match(rel):
        raise UnsafeContractPath("ABSOLUTE_WINDOWS_DRIVE", rel)
    if rel.startswith("~"):
        raise UnsafeContractPath("HOME_EXPANSION", rel)
    if rel.endswith("/"):
        raise UnsafeContractPath("TRAILING_SEPARATOR", rel)
    segments = rel.split("/")
    for seg in segments:
        if seg == "":
            raise UnsafeContractPath("EMPTY_SEGMENT", rel, "(doubled separator)")
        if seg == ".":
            raise UnsafeContractPath("DOT_SEGMENT", rel)
        if seg == "..":
            raise UnsafeContractPath("PARENT_TRAVERSAL", rel)
        if seg != seg.strip():
            raise UnsafeContractPath("SEGMENT_WHITESPACE", rel)
    if posixpath.normpath(rel) != rel:
        raise UnsafeContractPath("NOT_NORMALIZED", rel, f"(normpath -> {posixpath.normpath(rel)!r})")
    try:
        rel.encode("utf-8", "strict")
    except UnicodeEncodeError as exc:
        raise UnsafeContractPath("NOT_UTF8_ENCODABLE", rel, str(exc)) from None
    return rel


def require_safe_relative_path(rel: object, root: Path, *, allow_symlink_components: bool = False) -> Path:
    """Return ``root / rel`` as an absolute path after proving ``rel`` is a
    safe, normalized, repository-relative POSIX path whose real location lies
    under ``root``. Raises ``UnsafeContractPath`` BEFORE reading the target.

    Filesystem checks performed: the root must be an existing directory; every
    existing component of ``root / rel`` must not be a symlink (unless
    ``allow_symlink_components``), and ``os.path.realpath`` of the target must
    stay under ``realpath(root)`` (symlink escape). Nonexistent targets are
    permitted here (existence is the caller's check, with its own typed error).
    """
    rel = _lexical_check(rel)
    root = Path(root)
    if not root.is_dir():
        raise UnsafeContractPath("ROOT_NOT_A_DIRECTORY", str(root))
    real_root = os.path.realpath(str(root))
    target = root / rel
    # component-wise symlink refusal for every component that exists
    cur = Path(real_root)
    for seg in rel.split("/"):
        cur = cur / seg
        if os.path.lexists(cur) and os.path.islink(cur):
            if not allow_symlink_components:
                raise UnsafeContractPath("SYMLINK_COMPONENT", rel, f"(component {cur.name!r} is a symbolic link)")
            break
    real_target = os.path.realpath(str(target))
    if real_target != real_root and not real_target.startswith(real_root + os.sep):
        raise UnsafeContractPath("ESCAPES_ROOT", rel, f"(resolves to {real_target!r}, outside {real_root!r})")
    if real_target == real_root:
        raise UnsafeContractPath("IS_ROOT", rel)
    return target


def require_unique_normalized(paths: Iterable[object]) -> List[str]:
    """Lexically validate every path and refuse duplicates after normalization.
    Returns the validated list in input order."""
    seen = {}
    out: List[str] = []
    for rel in paths:
        rel = _lexical_check(rel)
        key = posixpath.normpath(rel)
        if key in seen:
            raise DuplicateContractPath(key, [seen[key], rel])
        seen[key] = rel
        out.append(rel)
    return out
