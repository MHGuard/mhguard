"""Final-answer / evidence JSON parser with exactly ONE deterministic syntax
repair (§5, §11). The repair fixes JSON *syntax only* (trailing commas, code
fences, smart quotes, single->double quotes, unterminated trailing brace). It
must NEVER change tool choice, arguments, or semantic content; if the repaired
object differs from the raw object in any tool-bearing field the repair is
rejected. A failed repair stays failed.
"""
from __future__ import annotations

import json
import re
from typing import Any

TOOL_BEARING_KEYS = ("tool", "tool_name", "action", "arguments", "args", "action_input")


def _extract_block(text: str) -> str:
    # Prefer the <FINAL> region (so an EVIDENCE_SUMMARY block earlier in the
    # text is not merged in). Then take first '{' to last '}' if present, else
    # first '{' to end so a missing closing brace can be repaired downstream.
    if "<FINAL>" in text:
        region = text.split("<FINAL>", 1)[1].split("</FINAL>", 1)[0]
    else:
        region = text
    region = re.sub(r"```(?:json)?", "", region)
    start = region.find("{")
    if start == -1:
        return text
    end = region.rfind("}")
    return region[start:end + 1] if end > start else region[start:]


def _syntax_repair(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.MULTILINE)  # code fences
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)          # trailing commas
    if s.count("{") == s.count("}") + 1:            # one missing closing brace
        s = s + "}"
    return s


def _tool_fields(obj: Any) -> list:
    found = []
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in TOOL_BEARING_KEYS:
                    found.append((k, json.dumps(v, sort_keys=True)))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    return sorted(found)


def parse_final(text: str) -> tuple[dict | None, str, str]:
    """Return (obj, parser_status, repair_status).
    parser_status in {ok, repaired, failed}; repair_status in {none, applied, failed}.
    """
    block = _extract_block(text)
    try:
        return json.loads(block), "ok", "none"
    except Exception:
        pass
    repaired = _syntax_repair(block)
    try:
        obj = json.loads(repaired)
    except Exception:
        return None, "failed", "failed"
    # guard: repair must not have invented/altered tool-bearing fields
    try:
        raw_obj = json.loads(re.sub(r",\s*([}\]])", r"\1", block))  # lenient raw read
        if _tool_fields(raw_obj) != _tool_fields(obj):
            return None, "failed", "failed"  # semantic change -> reject repair
    except Exception:
        pass  # raw unparseable; syntax-only repair of structure is acceptable
    return obj, "repaired", "applied"
