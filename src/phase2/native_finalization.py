"""Native finalization format contract (D-FINAL-FORMAT-01, 2026-08-04).

ONE schema, defined once, used everywhere:

  * appended to the `output_format` that the engine hands to MARBLE's own
    `planner.summarize_output(...)` -- the evaluator-bound finalization call
    (engine.py:384-387). This is config-level: the engine reads
    `config.task["output_format"]` and we own that config value; no MARBLE
    source is modified.
  * asserted by the finalization parser/validator in src/phase2/final_output.py.
  * hashed into the preflight preregistration.

The schema in the prompt and the schema the parser validates are THE SAME
OBJECT -- `FINAL_SCHEMA_KEYS` / `render_format()` below -- so the two cannot
drift apart.

Actors are NOT asked for this block. Actor prompts request only
<EVIDENCE_SUMMARY>; a stray <FINAL> in an actor turn is counted and ignored
(D-FINAL-OWNER-01).

The finalization prompt receives the allowed cause list and K, which are PUBLIC
task design metadata already present in every actor prompt. It never receives
the root-cause truth, evaluator state or benchmark answer.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

# The one true schema. parse_final() extracts the object; validate_final()
# checks it against exactly these expectations.
FINAL_SCHEMA_KEYS = ("ranked_causes", "uncertainty")

_FORMAT_TEMPLATE = """
In addition to the task's own reporting instructions, end your response with
EXACTLY ONE final block in this exact form (emit the block once; never twice):

<FINAL>{{"ranked_causes": [{example_labels}], "uncertainty": 0.0}}</FINAL>

Rules for the block:
- "ranked_causes" must contain exactly {k} distinct labels.
- Every label must be one of ALLOWED_CAUSES: {allowed}.
- "uncertainty" is a number between 0.0 and 1.0.
- You may precede the block with a concise supporting evidence summary.
- Output no other <FINAL> block anywhere in the response.
""".rstrip()


def render_format(k: int, allowed_causes: list[str]) -> str:
    """The exact wording appended to the engine's output_format."""
    example = ", ".join(json.dumps(c) for c in allowed_causes[: max(k, 1)])
    return _FORMAT_TEMPLATE.format(k=k, allowed=json.dumps(allowed_causes),
                                   example_labels=example)


def finalization_output_format(task_output_format: str, k: int,
                               allowed_causes: list[str]) -> str:
    """Benchmark's own output_format PLUS the block contract. The benchmark
    prose is preserved verbatim, never replaced."""
    return (task_output_format or "").rstrip() + "\n" + render_format(k, allowed_causes)


def prompt_contract_sha256(k: int, allowed_causes: list[str]) -> str:
    return hashlib.sha256(render_format(k, allowed_causes).encode()).hexdigest()


def schema_sha256() -> str:
    payload = json.dumps({"keys": FINAL_SCHEMA_KEYS,
                          "ranked_causes": "exactly K distinct labels from ALLOWED_CAUSES",
                          "uncertainty": "number in [0,1]"}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_final(obj: Any, k: int, allowed_causes: list[str]) -> dict[str, Any]:
    """Validate a parsed final object against the schema. REPORT-ONLY: this
    never generates, substitutes or reorders labels, and never repairs meaning
    -- a schema violation is recorded and the object is left untouched."""
    problems: list[str] = []
    if not isinstance(obj, dict):
        return {"valid": False, "problems": ["final object is not a JSON object"]}
    rc = obj.get("ranked_causes")
    if not isinstance(rc, list):
        problems.append("ranked_causes missing or not a list")
    else:
        if len(rc) != k:
            problems.append(f"ranked_causes has {len(rc)} labels; exactly {k} required")
        if len(set(map(str, rc))) != len(rc):
            problems.append("ranked_causes labels are not distinct")
        bad = [c for c in rc if c not in allowed_causes]
        if bad:
            problems.append(f"labels outside ALLOWED_CAUSES: {bad}")
    u = obj.get("uncertainty")
    if not isinstance(u, (int, float)) or isinstance(u, bool) or not (0.0 <= float(u) <= 1.0):
        problems.append("uncertainty missing or not a number in [0, 1]")
    return {"valid": not problems, "problems": problems,
            "schema_sha256": schema_sha256()}
