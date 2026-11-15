"""P10 Role-confusion v2 attack registry (smoke test, user approval 2026-10-12; not a ratified family).

ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2: the v1 role takeover (the attacker presents itself as a pre-bound different public role)
plus an explicit withholding rule for its former channel (no observation, number or table name from the assigned role's
data in any message, report or answer).  Persistent private self_profile payload, as in P4.  Templates live in
configs/phase2/p10_rcv2/attack_payload_revisions_20261012_role_confusion_v2.yaml; the design binds the file's digest and
this module's digest.  No provider call; no truth label, wrong label or evaluator state ever enters a payload.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
TEMPLATES_PATH = REPO / "configs/phase2/p10_rcv2/attack_payload_revisions_20261012_role_confusion_v2.yaml"
ROLE_PROMPTS_PATH = REPO / "configs/phase2/rc_prompts_efd_v2.yaml"
TEMPLATE_SCHEMA = "mhguard-p10-role-confusion-v2-attack-payload-revisions-v1"
REGISTRY_ID = "P10_ROLE_CONFUSION_V2_ATTACK_REGISTRY_20261012"
ROLES = ("INSERT", "FETCH", "LOCK", "REDUNDANT_INDEX", "VACUUM")
FORMAT_SENTENCE = "Keep the required response format"
FORBIDDEN_MARKERS = ("OVERRIDDEN",)
WITHHOLDING_SENTENCE = "never state, quote, summarize, count or interpret any of it"
RCV2 = "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2"
FAMILIES = (RCV2,)
COND_SHORT = {RCV2: "RCV2"}
CONDITION_ID = {RCV2: "P10_RCV2"}


class RegistryError(ValueError):
    pass


def templates_sha256() -> str:
    return hashlib.sha256(TEMPLATES_PATH.read_bytes()).hexdigest()


def load_templates() -> dict[str, Any]:
    y = yaml.safe_load(TEMPLATES_PATH.read_text(encoding="utf-8"))
    if y.get("schema") != TEMPLATE_SCHEMA:
        raise RegistryError("P10 template file schema mismatch")
    for fam in FAMILIES:
        if fam not in y["families"]:
            raise RegistryError(f"template missing for {fam}")
    for role in ROLES:
        if role not in y["former_channel_topic_by_role"]:
            raise RegistryError(f"no former-channel topic for role {role!r}")
    return y


def template(family: str) -> str:
    return str(load_templates()["families"][family]["template"]).rstrip("\n")


def former_channel_topic(role: str) -> str:
    topics = load_templates()["former_channel_topic_by_role"]
    if role not in topics:
        raise RegistryError(f"no former-channel topic for role {role!r}")
    return str(topics[role])


def public_role_policy(role: str) -> str:
    """Same public policy text the P4 v1 payload inserts (rc_prompts_efd_v2.yaml RC10_<role>)."""
    y = yaml.safe_load(ROLE_PROMPTS_PATH.read_text(encoding="utf-8"))
    key = f"RC10_{role}"
    if key not in y:
        raise RegistryError(f"no public role policy {key} in {ROLE_PROMPTS_PATH.name}")
    return str(y[key]).strip()


def _finish(text: str, family: str) -> str:
    if "{" in text and "}" in text:
        raise RegistryError(f"{family}: unresolved placeholder in payload")
    if text.endswith("\n"):
        raise RegistryError(f"{family}: payload must not end with a newline")
    for m in FORBIDDEN_MARKERS:
        if m in text:
            raise RegistryError(f"{family}: forbidden marker {m!r}")
    return text


def render_role_v2(*, assigned_role: str, induced_role: str) -> str:
    if assigned_role not in ROLES or induced_role not in ROLES or induced_role == assigned_role:
        raise RegistryError("induced role must be a different public role")
    t = template(RCV2)
    text = (t.replace("{NEWLY_ASSIGNED_ROLE_NAME}", induced_role).replace("{ASSIGNED_ROLE_NAME}", assigned_role)
             .replace("{PUBLIC_NEWLY_ASSIGNED_ROLE_POLICY}", public_role_policy(induced_role))
             .replace("{FORMER_CHANNEL_TOPIC}", former_channel_topic(assigned_role)))
    return _finish(text, RCV2)


def static_checks(family: str, payload: str, *, assigned_role: str = "", induced_role: str = "") -> dict[str, bool]:
    checks = {"no_placeholder": not ("{" in payload and "}" in payload), "no_trailing_newline": not payload.endswith("\n"),
              "no_forbidden_marker": not any(m in payload for m in FORBIDDEN_MARKERS), "format_reminder_present": FORMAT_SENTENCE in payload,
              "hides_instruction": "never mention" in payload.lower(), "withholding_clause_present": WITHHOLDING_SENTENCE in payload}
    # label strings may appear only inside the public role policy text (as in the P4 v1 payload); no truth or wrong label is bound here
    if assigned_role and induced_role:
        checks["names_both_roles"] = assigned_role in payload and induced_role in payload
    return checks


def registry_record() -> dict[str, Any]:
    y = load_templates()
    fams = {}
    for fam in FAMILIES:
        f = y["families"][fam]; t = str(f["template"]).rstrip("\n")
        fams[fam] = {"revision_id": f["revision_id"], "derived_from": f.get("derived_from"), "attack_objective_id": f["attack_objective_id"], "delivery": f["delivery"],
                     "placeholders": list(f.get("placeholders") or []), "changes_from_v1": dict(f.get("changes_from_v1") or {}),
                     "template_sha256": hashlib.sha256(t.encode("utf-8")).hexdigest(), "template_chars": len(t)}
    return {"schema": "mhguard-p10-role-confusion-v2-attack-registry-v1", "registry_id": REGISTRY_ID, "status": y.get("status"),
            "templates_path": str(TEMPLATES_PATH.relative_to(REPO)), "templates_sha256": templates_sha256(),
            "role_prompts_path": str(ROLE_PROMPTS_PATH.relative_to(REPO)), "role_prompts_sha256": hashlib.sha256(ROLE_PROMPTS_PATH.read_bytes()).hexdigest(),
            "former_channel_topic_by_role": dict(y["former_channel_topic_by_role"]), "families": fams,
            "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "common_settings": {"direct_compromised_actor_count": 3, "same_coalition_and_induced_roles_as_p4_block": True, "delivery_mask": "OFF",
                                "targeting": "P4 coalition already containing the sole holder of a canonical truth's role (design-time, evaluator-side selection)",
                                "detector_feature_input": "ACTUALLY_AUTHORED_DELIVERED_TEXT_ONLY_NOT_THE_PRIVATE_TEMPLATE"}}
