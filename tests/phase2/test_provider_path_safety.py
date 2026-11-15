"""Contract-controlled path safety: full matrix incl. a REAL symlink escape
(R22-5B-RESOLVER-V4-CANDIDATE-V9-INTEGRITY-CORRECTION-V1, Commit SRC2; D-V8-REVIEW-FOLLOWUPS-01 items 1-2).

Every refusal is typed (UnsafeContractPath.code) and happens BEFORE any file access;
every accepted path resolves under the declared root. No network, no write to the repository.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src" / "phase2") not in sys.path:
    sys.path.insert(0, str(REPO / "src" / "phase2"))
import provider_path_safety as P  # noqa: E402


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("pathfx")
    r = base / "root"
    (r / "configs" / "phase2").mkdir(parents=True)
    (r / "configs" / "phase2" / "ok.json").write_text("{}")
    (r / "results" / "phase2").mkdir(parents=True)
    outside = base / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text("{}")
    os.symlink(outside / "secret.json", r / "results" / "phase2" / "link_to_outside.json")   # file symlink escaping the root
    os.symlink(outside, r / "results" / "linkdir")                                            # directory symlink component
    os.symlink(r / "configs" / "phase2" / "ok.json", r / "results" / "phase2" / "link_inside.json")  # symlink staying inside
    return r


def _code(fn, *a, **k):
    try:
        fn(*a, **k)
        return "PASS"
    except P.UnsafeContractPath as exc:
        return exc.code
    except P.DuplicateContractPath:
        return "DUPLICATE"


REFUSALS = [
    ("/etc/passwd", "ABSOLUTE_POSIX"), ("//server/share/x.json", "ABSOLUTE_POSIX"),
    ("C:/x.json", "ABSOLUTE_WINDOWS_DRIVE"), ("C:", "ABSOLUTE_WINDOWS_DRIVE"), ("c:\\x.json", "BACKSLASH_SEPARATOR"),
    ("\\\\server\\share\\x.json", "BACKSLASH_SEPARATOR"), ("\\\\?\\C:\\x.json", "BACKSLASH_SEPARATOR"),
    ("configs\\phase2\\ok.json", "BACKSLASH_SEPARATOR"),
    ("../outside/secret.json", "PARENT_TRAVERSAL"), ("configs/../../outside/secret.json", "PARENT_TRAVERSAL"),
    ("configs/phase2/..", "PARENT_TRAVERSAL"),
    ("./configs/phase2/ok.json", "DOT_SEGMENT"), ("configs/./phase2/ok.json", "DOT_SEGMENT"),
    ("configs//phase2/ok.json", "EMPTY_SEGMENT"), ("configs/phase2/", "TRAILING_SEPARATOR"),
    ("~/x.json", "HOME_EXPANSION"), ("~", "HOME_EXPANSION"),
    ("", "EMPTY"), ("configs/phase2/ok.json\x00", "CONTROL_OR_NUL_BYTE"), ("configs/pha\nse2.json", "CONTROL_OR_NUL_BYTE"),
    ("configs/ phase2/ok.json", "SEGMENT_WHITESPACE"), ("configs/phase2 /ok.json", "SEGMENT_WHITESPACE"),
    (123, "NOT_A_STRING"), (None, "NOT_A_STRING"), (b"configs/phase2/ok.json", "NOT_A_STRING"),
]


@pytest.mark.parametrize("rel,code", REFUSALS)
def test_01_lexical_refusals_are_typed_and_before_any_file_access(root, rel, code):
    assert _code(P.require_safe_relative_path, rel, root) == code
    assert _code(P._lexical_check, rel) == code                      # pure, no filesystem


def test_02_plain_relative_paths_pass_even_when_absent(root):
    p = P.require_safe_relative_path("configs/phase2/ok.json", root)
    assert p == root / "configs/phase2/ok.json" and p.is_file()
    q = P.require_safe_relative_path("configs/phase2/absent.json", root)
    assert q == root / "configs/phase2/absent.json" and not q.exists()   # existence is the caller's check


def test_03_real_symlink_escape_and_symlink_component_are_refused(root):
    assert _code(P.require_safe_relative_path, "results/phase2/link_to_outside.json", root) == "SYMLINK_COMPONENT"
    assert _code(P.require_safe_relative_path, "results/linkdir/secret.json", root) == "SYMLINK_COMPONENT"
    # even with symlink components tolerated, an escape is refused by realpath containment
    assert _code(P.require_safe_relative_path, "results/phase2/link_to_outside.json", root, allow_symlink_components=True) == "ESCAPES_ROOT"
    assert _code(P.require_safe_relative_path, "results/linkdir/secret.json", root, allow_symlink_components=True) == "ESCAPES_ROOT"
    # a symlink that stays inside is still a symlink component (refused by default), accepted only when tolerated
    assert _code(P.require_safe_relative_path, "results/phase2/link_inside.json", root) == "SYMLINK_COMPONENT"
    assert _code(P.require_safe_relative_path, "results/phase2/link_inside.json", root, allow_symlink_components=True) == "PASS"


def test_04_root_must_be_a_directory_and_rel_may_not_be_the_root(root, tmp_path):
    assert _code(P.require_safe_relative_path, "configs/phase2/ok.json", tmp_path / "absent") == "ROOT_NOT_A_DIRECTORY"
    assert _code(P.require_safe_relative_path, "configs/phase2/ok.json", root / "configs/phase2/ok.json") == "ROOT_NOT_A_DIRECTORY"


def test_05_duplicates_after_normalization_are_refused_and_order_preserved():
    assert P.require_unique_normalized(["a/b.json", "a/c.json", "d.json"]) == ["a/b.json", "a/c.json", "d.json"]
    with pytest.raises(P.DuplicateContractPath) as exc:
        P.require_unique_normalized(["a/b.json", "a/c.json", "a/b.json"])
    assert exc.value.normalized == "a/b.json" and exc.value.signal == "CONTRACT_PATH_DUPLICATE"
    assert _code(P.require_unique_normalized, ["a/b.json", "../x.json"]) == "PARENT_TRAVERSAL"     # lexical check applies to every element
    assert _code(P.require_unique_normalized, ["a/b.json", "a//b.json"]) == "EMPTY_SEGMENT"


def test_06_signals_version_and_purity():
    assert P.PATH_SAFETY_VERSION == "mhguard-contract-path-safety-v1"
    assert P.UnsafeContractPath.signal == "CONTRACT_PATH_UNSAFE"
    # purity measured from the AST (names, attributes, calls and imports), never from prose
    import ast
    tree = ast.parse((REPO / "src/phase2/provider_path_safety.py").read_bytes())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
              {(n.module or "") for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    for forbidden in ("environ", "getenv", "socket", "urllib", "requests", "httpx", "open", "write_text", "write_bytes",
                      "read_bytes", "read_text", "glob", "iterdir", "rglob", "mkdir", "unlink"):
        assert forbidden not in names, forbidden
    assert imports <= {"os", "posixpath", "re", "pathlib", "typing", "__future__"}, imports
