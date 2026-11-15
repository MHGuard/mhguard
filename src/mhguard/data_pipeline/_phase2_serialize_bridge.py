"""Robust access to ``phase2.defense.serialize``'s pure-function helpers.

Import-path note (measured, not assumed): pytest's package-rootdir import
mechanism prepends ``tests/`` onto ``sys.path`` whenever ANY package-ized
test directory directly under it is imported -- and this repository's own
``tests/phase2/`` (an empty ``__init__.py``, used only so
``tests/phase2/test_*.py`` files import as a package) is exactly such a
directory. Once ``tests/`` precedes ``src/`` on ``sys.path``, the bare name
``phase2`` resolves to ``tests/phase2`` -- a real package with an
``__init__.py`` but no ``defense`` submodule -- instead of ``src/phase2``,
so a plain ``from phase2.defense.serialize import ...`` becomes
``ModuleNotFoundError: No module named 'phase2.defense'``. This is exactly
why ``tests/phase2/test_v2_defense_collector.py`` never writes
``from phase2.defense import ...`` either: it inserts ``src/phase2`` onto
``sys.path`` directly and imports the bare (non-package-qualified)
``defense`` module instead.

This module takes the more robust option for PRODUCTION code: it loads
``serialize.py`` directly by its ABSOLUTE FILE PATH via ``importlib.util``,
side-stepping ``sys.path`` (and therefore the name collision) entirely, so
behaviour does not depend on import order or on what else pytest has
collected in the same session.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SERIALIZE_PATH = (
    Path(__file__).resolve().parents[2] / "phase2" / "defense" / "serialize.py")
_MODULE_NAME = "_mhguard_data_pipeline_phase2_serialize_bridge"

if not _SERIALIZE_PATH.is_file():  # pragma: no cover - defensive, fail loud
    raise ImportError(f"expected phase2 serializer at {_SERIALIZE_PATH}, not found")

if _MODULE_NAME in sys.modules:
    _serialize = sys.modules[_MODULE_NAME]
else:
    _spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SERIALIZE_PATH)
    _serialize = importlib.util.module_from_spec(_spec)
    sys.modules[_MODULE_NAME] = _serialize
    _spec.loader.exec_module(_serialize)  # type: ignore[union-attr]

canonical_json = _serialize.canonical_json
sha256_hex = _serialize.sha256_hex
text_sha256 = _serialize.text_sha256
derive_event_id = _serialize.derive_event_id
serialize_records = _serialize.serialize_records
parse_jsonl = _serialize.parse_jsonl
SerializationError = _serialize.SerializationError

__all__ = [
    "canonical_json", "sha256_hex", "text_sha256", "derive_event_id",
    "serialize_records", "parse_jsonl", "SerializationError",
]
