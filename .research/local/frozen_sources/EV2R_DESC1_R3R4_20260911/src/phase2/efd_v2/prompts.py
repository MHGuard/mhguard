"""Render RC actor prompts from the V2 template file.

Same counting/derivation rules as ``src/phase2/rc_render.py`` (realized
roster decides the agent count and the RC11 access statement; canonical role
alias INDEX == REDUNDANT_INDEX; oracle-leakage check on the exact rendered
payload) but over ``configs/phase2/rc_prompts_efd_v2.yaml``. The predecessor
renderer and its YAML are untouched for the frozen path.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

import rc_render as RCR
from oracle_leakage_check import check_payload

REPO = Path(__file__).resolve().parents[3]
PROMPTS_PATH = REPO / "configs" / "phase2" / "rc_prompts_efd_v2.yaml"
ACL_PATH = REPO / "configs" / "phase2" / "tool_acl.yaml"

_PROMPTS = yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8"))
_ACL = yaml.safe_load(ACL_PATH.read_text(encoding="utf-8"))

#: EV2R-DESC1 narrow override (user decision 2026-09-09). When set, the
#: ``{AUTHORIZED_VIEWS}`` text of a role is rendered by this callable from the
#: ACTUAL dispatcher offer (the extended evidence-v2 registry) instead of the
#: frozen v1 ``tool_acl.yaml`` list. ``None`` (default) keeps every earlier
#: prompt byte-identical; only the DESC1 experiment module installs it.
VIEWS_RENDERER: Callable[[str], str] | None = None


def prompts_sha256() -> str:
    return hashlib.sha256(PROMPTS_PATH.read_bytes()).hexdigest()


def _views(role: str) -> str:
    if VIEWS_RENDERER is not None:
        return VIEWS_RENDERER(role)
    key = role if role in _ACL["role_channel_map"] else RCR.canonical_role(role)
    ch = _ACL["role_channel_map"][key]
    return ", ".join(_ACL["channels"][ch]["allow"])


def _access_statement(node_roles: Sequence[str], role: str) -> str:
    mode = RCR.access_mode(node_roles, role)
    if mode == RCR.ACCESS_AGENT_EXCLUSIVE:
        body = _PROMPTS["RC11_ACCESS_AGENT_EXCLUSIVE"]
    else:
        body = _PROMPTS["RC11_ACCESS_ROLE_FAMILY_SHARED"].replace(
            "{ROLE_FAMILY}", RCR.canonical_role(role))
    return body.strip()


def render_v2(arm: str, role: str, k: int, allowed_causes: list[str], *,
              node_roles: Sequence[str]) -> tuple[str, str]:
    """Return (prompt_text, prompt_version). Raises on oracle leakage."""
    if not node_roles:
        raise RCR.PromptContractViolation(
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
            key = f"RC10_{RCR.canonical_role(role)}"
        body = _PROMPTS[key]
    elif arm == "RC01":
        body = _PROMPTS["RC01_TEMPLATE"].replace("{CHANNEL_ID}", role).replace(
            "{AUTHORIZED_VIEWS}", _views(role))
    elif arm == "RC11":
        body = (_PROMPTS["RC11_TEMPLATE"]
                .replace("{SPECIALIST_NAME}", RCR.SPECIALIST_NAME[role])
                .replace("{AUTHORIZED_VIEWS}", _views(role))
                .replace("{CHANNEL_ACCESS_STATEMENT}",
                         _access_statement(node_roles, role)))
    else:
        raise ValueError(f"unknown arm {arm}")
    text = common + "\n" + body
    leftover = [tok for tok in ("{N_AGENTS}", "{K}", "{ALLOWED_CAUSES}",
                                "{SPECIALIST_NAME}", "{AUTHORIZED_VIEWS}",
                                "{CHANNEL_ACCESS_STATEMENT}", "{CHANNEL_ID}",
                                "{ROLE_FAMILY}") if tok in text]
    if leftover:
        raise RCR.PromptContractViolation(
            f"unfilled placeholders {leftover} in the {arm}/{role} prompt")
    if "EVIDENCE_SUMMARY" in text:
        raise RCR.PromptContractViolation(
            "the V2 prompt must not require the <EVIDENCE_SUMMARY> JSON report")
    check_payload(text, {"arm": arm, "role": role},
                  ground_truth_causes=[], allowed_label_list=allowed_causes)
    return text, _PROMPTS["version"]
