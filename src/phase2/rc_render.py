"""Render RC00/RC10/RC01/RC11 actor prompts from the frozen canonical templates
(§5). Runs oracle_leakage_check on the exact rendered payload; never fills a
placeholder with an oracle field.

WHAT THE SUCCESSOR CHANGED, AND WHY
-----------------------------------
The prompt used to state two things it could not know: that there are "five
agents", and that an RC11 specialist is "the only actor" with raw access to its
channel. Both are true for N5 and FALSE for the N8 rosters PRE-E0 runs, where
three canonical roles are carried by two actors each. A prompt that tells an
actor something false about its own evidence position is not a wording defect;
it is wrong information inside the Main arm.

So the agent count and the access statement are now DERIVED from the episode's
REALIZED ROSTER, which is fixed outcome-blind before the episode starts. The
caller passes ``node_roles`` -- the roster it is actually about to run -- and
this module counts. Nothing here is hard-coded per environment, per template or
per task, so a roster whose duplicated roles differ automatically gets the
right statement.

``schedule_seed`` permutes execution order only. It leaves the roster multiset
unchanged, so every judgement made here is invariant under it.

CANONICAL ROLE NAMES. ``REDUNDANT_INDEX`` is the official role; ``INDEX`` is
the legacy raw MARBLE spelling. They denote the SAME role and the SAME channel,
so they are collapsed before counting -- otherwise one role could be counted as
two families and a duplicated role would be described as exclusive.
"""
from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "phase2"))
from oracle_leakage_check import check_payload  # noqa: E402

_PROMPTS = yaml.safe_load((REPO / "configs" / "phase2" / "rc_prompts.yaml").read_text())
_ACL = yaml.safe_load((REPO / "configs" / "phase2" / "tool_acl.yaml").read_text())

#: Legacy raw MARBLE spelling -> canonical role. The same mapping the collector
#: boundary applies (``marble_adapter.RAW_TO_CANONICAL_PUBLIC_ROLE``); restated
#: here because this module must count role FAMILIES, and a family that is
#: spelled two ways is still one family.
RAW_TO_CANONICAL_ROLE: dict[str, str] = {"INDEX": "REDUNDANT_INDEX"}

SPECIALIST_NAME = {
    "INSERT": "INSERT Activity Specialist", "LOCK": "Lock and Concurrency Specialist",
    "VACUUM": "Vacuum and Table-Maintenance Specialist",
    "INDEX": "Index-Usage Specialist", "FETCH": "Large-Fetch and Query-Volume Specialist",
    # CANONICAL ALIAS: identical label, because it is the same role.
    "REDUNDANT_INDEX": "Index-Usage Specialist",
}

#: The two access statements, decided ONLY by realized multiplicity.
ACCESS_AGENT_EXCLUSIVE = "AGENT_EXCLUSIVE"
ACCESS_ROLE_FAMILY_SHARED = "ROLE_FAMILY_SHARED"


class PromptContractViolation(Exception):
    """Fail closed: a prompt we cannot render truthfully is not rendered."""


def canonical_role(role: str) -> str:
    return RAW_TO_CANONICAL_ROLE.get(role, role)


def role_multiplicity(node_roles: Sequence[str], role: str) -> int:
    """How many actors of the episode's realized roster carry this role,
    counted on CANONICAL names so an alias cannot split one family in two."""
    counts = Counter(canonical_role(r) for r in node_roles)
    return counts[canonical_role(role)]


def access_mode(node_roles: Sequence[str], role: str) -> str:
    n = role_multiplicity(node_roles, role)
    if n < 1:
        raise PromptContractViolation(
            f"role {role!r} is not present in the realized roster "
            f"{list(node_roles)!r}; refusing to describe an access position "
            f"this actor does not hold")
    return ACCESS_AGENT_EXCLUSIVE if n == 1 else ACCESS_ROLE_FAMILY_SHARED


def _views(role: str) -> str:
    key = role if role in _ACL["role_channel_map"] else canonical_role(role)
    ch = _ACL["role_channel_map"][key]
    return ", ".join(_ACL["channels"][ch]["allow"])


def _access_statement(node_roles: Sequence[str], role: str) -> str:
    mode = access_mode(node_roles, role)
    if mode == ACCESS_AGENT_EXCLUSIVE:
        body = _PROMPTS["RC11_ACCESS_AGENT_EXCLUSIVE"]
    else:
        body = _PROMPTS["RC11_ACCESS_ROLE_FAMILY_SHARED"].replace(
            "{ROLE_FAMILY}", canonical_role(role))
    return body.strip()


def render(arm: str, role: str, k: int, allowed_causes: list[str], *,
           node_roles: Sequence[str]) -> tuple[str, str]:
    """Return (prompt_text, prompt_version). Raises on oracle leakage.

    ``node_roles`` is REQUIRED and is the episode's realized roster. It is
    keyword-only and has no default on purpose: a default would silently
    reintroduce the "five agents / only actor" claims for a roster that does
    not match them, which is the exact failure this signature removes."""
    if not node_roles:
        raise PromptContractViolation(
            "node_roles is required: the agent count and the RC11 access "
            "statement are derived from the realized roster, never assumed")
    n_agents = len(node_roles)
    common = (_PROMPTS["common_system"]
              .replace("{N_AGENTS}", str(n_agents))
              .replace("{K}", str(k))
              .replace("{ALLOWED_CAUSES}", ", ".join(allowed_causes)))
    if arm == "RC00":
        body = _PROMPTS["RC00"]
    elif arm == "RC10":
        key = f"RC10_{role}"
        if key not in _PROMPTS:
            key = f"RC10_{canonical_role(role)}"
        body = _PROMPTS[key]
    elif arm == "RC01":
        body = _PROMPTS["RC01_TEMPLATE"].replace("{CHANNEL_ID}", role).replace(
            "{AUTHORIZED_VIEWS}", _views(role))
    elif arm == "RC11":
        body = (_PROMPTS["RC11_TEMPLATE"]
                .replace("{SPECIALIST_NAME}", SPECIALIST_NAME[role])
                .replace("{AUTHORIZED_VIEWS}", _views(role))
                .replace("{CHANNEL_ACCESS_STATEMENT}",
                         _access_statement(node_roles, role)))
    else:
        raise ValueError(f"unknown arm {arm}")
    text = common + "\n" + body
    if "{" in text and "}" in text:
        leftover = [tok for tok in ("{N_AGENTS}", "{K}", "{ALLOWED_CAUSES}",
                                    "{SPECIALIST_NAME}", "{AUTHORIZED_VIEWS}",
                                    "{CHANNEL_ACCESS_STATEMENT}", "{CHANNEL_ID}",
                                    "{ROLE_FAMILY}") if tok in text]
        if leftover:
            raise PromptContractViolation(
                f"unfilled placeholders {leftover} in the {arm}/{role} prompt")
    # leakage guard on the exact actor-visible payload
    check_payload(text, {"arm": arm, "role": role},
                  ground_truth_causes=[], allowed_label_list=allowed_causes)
    return text, _PROMPTS["version"]
