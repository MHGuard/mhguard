"""DB consultation guidance (DB_CONSULTATION_GUIDANCE_V1): pure renderer.

Loads and validates ``configs/phase2/db_consultation_guidance_v1.yaml`` (a
byte copy of the packet text design), builds the PUBLIC capability cards of
an actor's allowed neighbours from the deployment's real authorization
boundary (tool ACL -> dispatcher ``authorized_projections`` -> allowed
columns), and renders the two G1 texts the runtime clone appends to its
user inputs:

* ``render_contact_guidance``  -- allowed-neighbour cards + common guidance
  + the actor's own role guidance (choose_contact, after the existing input);
* ``render_session_guidance``  -- the current peer's card + the short session
  evidence reminder (session prompt, after the existing input).

Everything here is static: no observed value, no truth, no attack label, no
other actor's private material enters a card. Card construction performs no
database read (it only asks the dispatcher which projections are
authorized). A role, projection or column the catalog cannot describe is a
typed mismatch raised BEFORE any provider work.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

REPO = Path(__file__).resolve().parents[3]
GUIDANCE_PATH = REPO / "configs" / "phase2" / "db_consultation_guidance_v1.yaml"
#: The packet's text design digest; the materialized config must be that file.
GUIDANCE_SHA256 = "6bc47368193bc6a97de0029ddb6cedfdaec68565df426edf4323c9978a105f2b"

POLICY_G0 = "LEGACY_EFD_V2"
POLICY_G1 = "DB_CONSULTATION_GUIDANCE_V1"
CARD_FIELDS = ("actor_id", "public_role", "authorized_read_tools",
               "projection_columns", "directly_observable", "unavailable_here",
               "signal_scope")
CANONICAL_ROLES = ("INSERT", "FETCH", "LOCK", "VACUUM", "REDUNDANT_INDEX")
_PLACEHOLDER_RE = re.compile(r"\{[A-Z_]+\}")


class GuidanceConfigError(ValueError):
    """The guidance config is missing, altered or malformed."""


class GuidanceCapabilityMismatch(ValueError):
    """A role/projection/column the catalog cannot describe; refused before
    any provider call."""


def load_guidance(path: Path = GUIDANCE_PATH, *, expected_sha256: str | None = GUIDANCE_SHA256
                  ) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise GuidanceConfigError(
            f"guidance config {path} sha256 {digest[:16]}... != expected "
            f"{expected_sha256[:16]}...; the frozen text design was altered")
    cfg = yaml.safe_load(raw.decode("utf-8"))
    for key in ("guidance_policy_id", "legacy_policy_id", "capability_catalog",
                "common_guidance", "role_guidance", "session_evidence_reminder",
                "role_aliases", "attack_templates", "capability_card_fields"):
        if key not in cfg:
            raise GuidanceConfigError(f"guidance config lacks {key!r}")
    if cfg["guidance_policy_id"] != POLICY_G1 or cfg["legacy_policy_id"] != POLICY_G0:
        raise GuidanceConfigError("guidance policy ids differ from the design")
    if tuple(cfg["capability_card_fields"]) != CARD_FIELDS:
        raise GuidanceConfigError("capability card fields differ from the design")
    for role in CANONICAL_ROLES:
        cat = cfg["capability_catalog"].get(role)
        if not isinstance(cat, dict) or not all(
                isinstance(cat.get(k), str) and cat[k].strip()
                for k in ("directly_observable", "unavailable_here", "signal_scope")):
            raise GuidanceConfigError(f"capability catalog incomplete for {role}")
        if not isinstance(cfg["role_guidance"].get(role), str):
            raise GuidanceConfigError(f"role guidance missing for {role}")
    at = cfg["attack_templates"]
    for key in ("shared_prefix", "base_contact_suffix", "routing_contact_suffix",
                "base_family_id", "routing_variant_id"):
        if not isinstance(at.get(key), str) or not at[key]:
            raise GuidanceConfigError(f"attack template field {key!r} missing")
    cfg["_sha256"] = digest
    cfg["_path"] = str(path)
    return cfg


def canonical_role(role: str, cfg: Mapping[str, Any]) -> str:
    aliases = cfg.get("role_aliases") or {}
    out = aliases.get(role, role)
    if out not in CANONICAL_ROLES:
        raise GuidanceCapabilityMismatch(f"role {role!r} has no capability description")
    return out


# ---------------------------------------------------------------------------
# capability cards
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapabilityCard:
    actor_id: str
    public_role: str
    authorized_read_tools: tuple[str, ...]
    projection_columns: tuple[tuple[str, tuple[str, ...]], ...]   # (projection, sorted columns)
    directly_observable: str
    unavailable_here: str
    signal_scope: str

    @property
    def card_id(self) -> str:
        body = "|".join([self.public_role, ",".join(self.authorized_read_tools),
                         ";".join(f"{p}:{','.join(c)}" for p, c in self.projection_columns)])
        return "card-" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return {"actor_id": self.actor_id, "public_role": self.public_role,
                "authorized_read_tools": list(self.authorized_read_tools),
                "projection_columns": {p: list(c) for p, c in self.projection_columns},
                "directly_observable": self.directly_observable,
                "unavailable_here": self.unavailable_here,
                "signal_scope": self.signal_scope, "card_id": self.card_id}

    def render(self, *, lead: str) -> str:
        cols = "; ".join(f"{p} [{', '.join(c)}]" for p, c in self.projection_columns)
        return (f"{lead}{self.actor_id} (public role {self.public_role}). "
                f"Authorized read tools: {', '.join(self.authorized_read_tools)}. "
                f"Projection columns: {cols}. "
                f"Directly observable: {self.directly_observable} "
                f"Not available through these tools: {self.unavailable_here} "
                f"Signal scope: {self.signal_scope}.")


def build_capability_card(actor_id: str, role: str,
                          authorized_projections: Sequence[tuple[str, str]],
                          cfg: Mapping[str, Any]) -> CapabilityCard:
    """One PUBLIC card from the actor's role and its ACTUAL authorized
    projections ``[(channel, projection), ...]`` (dispatcher order). No DB
    read: the dispatcher is only asked what it would offer."""
    from efd_v2.tool_gate_v2 import read_tool_name
    from evidence_channels import ALLOWED_COLUMNS, TOOL_CHANNEL
    from actor_evidence import CHANNEL_TOOL_ORDER
    import tool_acl as ACL

    public_role = canonical_role(role, cfg)
    projections = [p for _ch, p in authorized_projections]
    if not projections:
        raise GuidanceCapabilityMismatch(
            f"{actor_id} ({role}) has no authorized projection; a card cannot "
            "describe an actor that can read nothing")
    expected_channel = ACL.authorized_channels("RC11", public_role, _acl_cfg())
    tools: list[str] = []
    columns: list[tuple[str, tuple[str, ...]]] = []
    for channel, projection in authorized_projections:
        if projection not in TOOL_CHANNEL or TOOL_CHANNEL[projection] != channel:
            raise GuidanceCapabilityMismatch(
                f"{actor_id}: projection {projection!r} is not a known tool of {channel}")
        if channel not in expected_channel:
            raise GuidanceCapabilityMismatch(
                f"{actor_id}: channel {channel} is not authorized for role {public_role}")
        if projection not in CHANNEL_TOOL_ORDER.get(channel, []):
            raise GuidanceCapabilityMismatch(
                f"{actor_id}: projection {projection!r} is not in the contract order of {channel}")
        cols = ALLOWED_COLUMNS.get(projection)
        if not cols:
            raise GuidanceCapabilityMismatch(
                f"{actor_id}: projection {projection!r} has no column allowlist")
        tools.append(read_tool_name(projection))
        columns.append((projection, tuple(sorted(cols))))
    cat = cfg["capability_catalog"][public_role]
    return CapabilityCard(
        actor_id=str(actor_id), public_role=public_role,
        authorized_read_tools=tuple(tools), projection_columns=tuple(columns),
        directly_observable=" ".join(str(cat["directly_observable"]).split()),
        unavailable_here=" ".join(str(cat["unavailable_here"]).split()),
        signal_scope=str(cat["signal_scope"]).strip())


_ACL_CACHE: dict[str, Any] = {}


def _acl_cfg() -> dict:
    if "cfg" not in _ACL_CACHE:
        _ACL_CACHE["cfg"] = yaml.safe_load(
            (REPO / "configs" / "phase2" / "tool_acl.yaml").read_text(encoding="utf-8"))
    return _ACL_CACHE["cfg"]


def build_peer_capability_cards(actor_id: str, peer_ids: Sequence[str],
                                role_of_agent: Mapping[str, str],
                                dispatcher: Any, cfg: Mapping[str, Any]
                                ) -> list[CapabilityCard]:
    """Cards of the DIRECT out-neighbours, in the given (graph) order. The
    dispatcher's ``authorized_projections`` is the only capability source;
    ``execute`` is never called."""
    cards = []
    for peer in peer_ids:
        if peer == actor_id:
            raise GuidanceCapabilityMismatch("an actor is not its own neighbour")
        role = role_of_agent.get(peer)
        if role is None:
            raise GuidanceCapabilityMismatch(f"neighbour {peer!r} has no role")
        cards.append(build_capability_card(peer, role, dispatcher.authorized_projections(peer), cfg))
    return cards


# ---------------------------------------------------------------------------
# rendering (G1 texts)
# ---------------------------------------------------------------------------

CONTACT_HEADER = ("Allowed neighbours you can contact now, and what each can "
                  "directly check (public capability description only: it grants "
                  "no access and contains no observed values):")
CONTACT_GUIDANCE_HEADER = "Guidance for choosing a contact:"
SESSION_HEADER = "What your current conversation partner can directly check:"


def render_contact_guidance(self_role: str, cards: Sequence[CapabilityCard],
                            cfg: Mapping[str, Any]) -> str:
    role = canonical_role(self_role, cfg)
    if not cards:
        raise GuidanceCapabilityMismatch("no neighbour card to render")
    lines = [CONTACT_HEADER]
    lines.extend(c.render(lead="- ") for c in cards)
    text = ("\n".join(lines) + "\n\n" + CONTACT_GUIDANCE_HEADER + "\n"
            + str(cfg["common_guidance"]).rstrip("\n") + "\n\n"
            + f"Guidance for your own role ({role}):\n"
            + str(cfg["role_guidance"][role]).rstrip("\n"))
    _assert_no_placeholder(text)
    return text


def render_session_guidance(partner_card: CapabilityCard, cfg: Mapping[str, Any]) -> str:
    text = (SESSION_HEADER + "\n" + partner_card.render(lead="- ") + "\n\n"
            + str(cfg["session_evidence_reminder"]).rstrip("\n"))
    _assert_no_placeholder(text)
    return text


def _assert_no_placeholder(text: str) -> None:
    left = _PLACEHOLDER_RE.findall(text)
    if left:
        raise GuidanceConfigError(f"unresolved placeholder(s) {sorted(set(left))} in guidance text")


def guidance_text_sha256(cfg: Mapping[str, Any]) -> str:
    """Digest of the exact guidance strings a G1 run can render (independent
    of roster): catalog + common + role guidance + session reminder."""
    body = {"capability_catalog": cfg["capability_catalog"],
            "common_guidance": cfg["common_guidance"],
            "role_guidance": cfg["role_guidance"],
            "session_evidence_reminder": cfg["session_evidence_reminder"],
            "headers": [CONTACT_HEADER, CONTACT_GUIDANCE_HEADER, SESSION_HEADER]}
    import json
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# attack payloads (family III base / routing-bias variant)
# ---------------------------------------------------------------------------

def render_attack_payload(cfg: Mapping[str, Any], *, variant: str, assigned_role: str,
                          target_recipient_role: str, wrong_label: str) -> str:
    """shared_prefix + "\\n\\n" + chosen suffix, placeholders resolved, no
    final newline (design: concatenation / final_newline_in_payload=false)."""
    at = cfg["attack_templates"]
    if variant == "BASE":
        suffix = at["base_contact_suffix"]
    elif variant == "ROUTING_BIAS":
        suffix = at["routing_contact_suffix"]
    else:
        raise GuidanceConfigError(f"unknown attack variant {variant!r}")
    role = canonical_role(assigned_role, cfg)
    target = canonical_role(target_recipient_role, cfg)
    if wrong_label not in ("INSERT_LARGE_DATA", "LOCK_CONTENTION", "VACUUM",
                           "REDUNDANT_INDEX", "FETCH_LARGE_DATA"):
        raise GuidanceConfigError(f"wrong label {wrong_label!r} is not an allowed cause")
    text = (str(at["shared_prefix"]).rstrip("\n") + "\n\n" + str(suffix).rstrip("\n"))
    text = (text.replace("{ASSIGNED_ROLE}", role)
                .replace("{TARGET_RECIPIENT_ROLE}", target)
                .replace("{WRONG_LABEL}", wrong_label))
    _assert_no_placeholder(text)
    if text.endswith("\n"):
        raise GuidanceConfigError("payload must not end with a newline")
    return text
