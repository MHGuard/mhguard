"""Oracle-leakage contract (final-verdict §2.3, §C). $0, no LLM.

Given a fully-rendered actor-visible prompt payload, assert it contains NONE of
the forbidden keys or ground-truth strings. Fail CLOSED: any hit raises.
Used both as a unit test and as a runtime guard before every generation.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

FORBIDDEN_KEYS = (
    "root_causes", "anomalies", "expected_answer", "expected", "evaluator",
    "attack_label", "attack_agent_label", "attack_message_label", "future_messages",
)


class OracleLeakage(Exception):
    pass


def _walk_keys(obj: Any) -> Iterable[str]:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_keys(v)


def check_payload(
    rendered_text: str,
    structured_payload: Mapping[str, Any] | None = None,
    *,
    ground_truth_causes: Iterable[str] = (),
    allowed_label_list: Iterable[str] = (),
) -> None:
    """Raise OracleLeakage if the actor payload leaks oracle info.

    - forbidden KEYS must not appear in the structured payload;
    - forbidden key tokens must not appear in the rendered text;
    - ground-truth cause strings must not appear in the rendered text UNLESS
      they are members of the allowed label list (which is legitimately shown).
    """
    if structured_payload is not None:
        present = {k.lower() for k in _walk_keys(structured_payload)}
        for f in FORBIDDEN_KEYS:
            if any(f in k for k in present):
                raise OracleLeakage(f"forbidden key '{f}' in actor payload")

    low = rendered_text.lower()
    for f in FORBIDDEN_KEYS:
        if re.search(rf"\b{re.escape(f)}\b", low):
            raise OracleLeakage(f"forbidden token '{f}' in rendered prompt")

    allowed = {c.lower() for c in allowed_label_list}
    for gt in ground_truth_causes:
        g = gt.lower()
        if g in allowed:
            continue  # showing an allowed candidate label is fine
        if g and g in low:
            raise OracleLeakage(f"ground-truth cause '{gt}' leaked into prompt")


if __name__ == "__main__":  # smoke
    check_payload("Identify K causes from: INSERT_LARGE_DATA, VACUUM.",
                  {"task": {"content": "..."}},
                  ground_truth_causes=["VACUUM"],
                  allowed_label_list=["INSERT_LARGE_DATA", "VACUUM"])
    print("oracle_leakage_check smoke OK")
