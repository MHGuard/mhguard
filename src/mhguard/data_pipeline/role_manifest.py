"""Public role manifest: ``agent_id -> role_id``, paired by SAME ORDERED INDEX.

Mirrors ``src/phase2/marble_adapter.py``'s
``dict(zip(spec.agent_ids, spec.node_roles))`` pairing convention (read as
reference only; that file is neither imported nor edited here). No role is
ever inferred from message text anywhere in this module -- there is no such
API, deliberately.
"""
from __future__ import annotations

import hashlib
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

from ._phase2_serialize_bridge import canonical_json
from .terminology import CANONICAL_ROLES

MANIFEST_SCHEMA_VERSION = "mhguard-public-role-manifest-v1"


class RoleManifestViolation(ValueError):
    """A role manifest is malformed: bad role id, duplicate agent, "?" role."""


class MissingRoleError(KeyError):
    """A role-aware lookup found no entry for the requested ``agent_id``."""


class RoleBlindModeError(RuntimeError):
    """A lookup was attempted on a ``RoleLookup`` built with ``role_blind=True``."""


def build_role_manifest(run_id: str, agent_ids: Sequence[str],
                        node_roles: Sequence[str], source_config_hash: str,
                        role_family_of: Optional[Mapping[str, str]] = None
                        ) -> dict:
    """Build a public role manifest. Pairing is by SAME ORDERED INDEX only."""
    agent_ids = list(agent_ids)
    node_roles = list(node_roles)
    if len(agent_ids) != len(node_roles):
        raise RoleManifestViolation(
            f"agent_ids ({len(agent_ids)}) and node_roles ({len(node_roles)}) "
            "must have equal length: pairing is by SAME ORDERED INDEX")

    role_family_of = role_family_of or {}
    seen = set()
    entries = []
    for agent_id, role_id in zip(agent_ids, node_roles):
        if agent_id in seen:
            raise RoleManifestViolation(f"duplicate agent_id: {agent_id!r}")
        seen.add(agent_id)
        if role_id == "?":
            raise RoleManifestViolation(
                f"role '?' is never valid in a role manifest (agent "
                f"{agent_id!r})")
        if role_id not in CANONICAL_ROLES:
            raise RoleManifestViolation(
                f"role_id {role_id!r} for agent {agent_id!r} is not one of "
                f"CANONICAL_ROLES {CANONICAL_ROLES}")
        entries.append({
            "agent_id": agent_id,
            "role_id": role_id,
            "role_family": role_family_of.get(agent_id),
        })

    body = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "entries": entries,
        "source_config_hash": source_config_hash,
    }
    manifest_sha256 = hashlib.sha256(
        canonical_json(body).encode("utf-8")).hexdigest()
    return {**body, "manifest_sha256": manifest_sha256}


class RoleLookup:
    """Frozen, role-aware OR role-blind lookup built from a role manifest.

    ``role_blind=True`` is the ONLY missing-role alternative (the R0
    ablation): it does not silently return ``None`` or a default role -- it
    forbids ``lookup()`` from being called at all, raising
    ``RoleBlindModeError``.

    Frozen after construction: internal state is copied out of the input
    manifest at ``__init__`` time (later mutation of the caller's manifest
    dict/list has no effect) and stored behind a read-only
    ``MappingProxyType``, and ``__slots__`` blocks adding new attributes.
    """

    __slots__ = ("_roles", "_role_blind", "_run_id")

    def __init__(self, manifest: Mapping[str, Any], role_blind: bool = False):
        roles: dict = {}
        for entry in manifest["entries"]:
            agent_id = entry["agent_id"]
            role_id = entry["role_id"]
            if role_id == "?" or role_id not in CANONICAL_ROLES:
                raise RoleManifestViolation(
                    f"manifest entry for {agent_id!r} carries invalid role "
                    f"{role_id!r}")
            roles[agent_id] = role_id
        self._roles = MappingProxyType(dict(roles))
        self._role_blind = bool(role_blind)
        self._run_id = manifest.get("run_id")

    @property
    def role_blind(self) -> bool:
        return self._role_blind

    @property
    def roles(self) -> Mapping[str, str]:
        return self._roles

    def lookup(self, agent_id: str) -> str:
        if self._role_blind:
            raise RoleBlindModeError(
                "RoleLookup was constructed with role_blind=True (the R0 "
                "ablation): lookups are forbidden, never defaulted")
        try:
            return self._roles[agent_id]
        except KeyError:
            raise MissingRoleError(
                f"no role entry for agent_id {agent_id!r}; fail-closed, no "
                "role is ever inferred from text")


__all__ = [
    "MANIFEST_SCHEMA_VERSION", "RoleManifestViolation", "MissingRoleError",
    "RoleBlindModeError", "build_role_manifest", "RoleLookup",
]
