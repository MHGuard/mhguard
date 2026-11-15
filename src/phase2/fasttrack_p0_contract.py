"""Fast Track P0 machine-contract loader, environment resolution and
deterministic cell/episode identity.

Single machine-readable runtime authority:
``configs/phase2/mhguard_fasttrack_p0_machine_contract_v1.json`` (user custom
decision set, 2026-08-29). Planning Markdown is NEVER read at runtime.

WHAT THIS MODULE OWNS
=====================
* strict, fail-closed loading of the machine contract (closed top-level key
  set; duplicate JSON keys refused; schema pinned);
* the canonical five-field environment identity document and its sha256;
* resolution of a structural environment + role-node assignment +
  schedule seed into the concrete (agent_ids, node_roles, relation_pairs,
  topology_id, topology_hash) the single-episode boundary consumes;
* the deterministic ``cell_id`` (exactly the eight ratified scientific
  fields) and ``episode_id = sha256({cell_id, replacement_ordinal})``.

AGENT ID CONVENTION (measured constraint, disclosed)
====================================================
Runtime agent ids are ``agent1..agentN``: the adapter's speaker attribution
regex (``marble_adapter.AGENT_RE``) parses ``You are <id>:`` and the roster
module's slot ids (``ILV:INSERT:0``) contain ``:``, which that upstream
prompt shape cannot carry. The roster slot identity is therefore preserved as
AUDIT metadata (``actor_slot_ids``) while the runtime ids stay MARBLE-safe.
Role-node assignment and schedule permutations reindex the relation pairs
consistently, so the (agent_id -> role) map and the undirected edge multiset
over agent ids are invariant to the schedule order.

Importing this module executes nothing and reads nothing.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mhguard.e0 import mesh as e0_mesh
from mhguard.e0 import roster as e0_roster

__all__ = [
    "CONTRACT_REL",
    "CONTRACT_SCHEMA",
    "DERIVATION_SALT",
    "FastTrackContractViolation",
    "load_machine_contract",
    "canonical_json_bytes",
    "sha256_bytes",
    "environment_manifest_document",
    "environment_manifest_sha256",
    "ResolvedStructuralEnvironment",
    "resolve_structural_environment",
    "cell_id_payload",
    "compute_cell_id",
    "compute_episode_id",
]

CONTRACT_REL = "configs/phase2/mhguard_fasttrack_p0_machine_contract_v1.json"
CONTRACT_SCHEMA = "mhguard-fasttrack-p0-machine-contract-v1"

#: Salt of every deterministic permutation this module derives (machine
#: contract ``role_node_assignment`` / ``schedule_seed`` permutation rules).
DERIVATION_SALT = "mhguard-fasttrack-p0-v1"

#: The closed top-level key set of the machine contract. An unknown or
#: missing key is a refusal: the contract is the single runtime authority and
#: silently tolerating drift in it would defeat the point of having one.
#: Blocks a STAGE successor may add on top of the closed P0 set. A P3
#: contract carries its stage design here instead of forking the schema.
_STAGE_OPTIONAL_TOP_KEYS = ("p3_stage_design",)

_CONTRACT_TOP_KEYS = (
    "schema", "contract_version", "plan_id", "status", "ratification",
    "runtime_role", "planning_markdown_read_at_runtime", "rc_semantics",
    "canonical_environment_identity", "role_node_assignment", "schedule_seed",
    "cell_identity", "conditions", "episode_success", "support_floors",
    "unit8_stage_scoped_readiness", "mask_semantics", "o_ab_e_ab",
    "checkpoint_mapping", "manifest_runner_rules",
)

#: The exact eight scientific cell-identity fields (machine contract
#: ``cell_identity.cell_id_payload_fields_exact``).
CELL_ID_FIELDS = (
    "task_id", "environment_manifest_sha256", "condition_id",
    "replication_block_id", "schedule_seed", "role_node_assignment_id",
    "attack_instance_id", "stochastic_draw_index",
)

#: P3 adds exactly ONE identity axis: the pre-registered oracle target. Two
#: cells that differ only in which actor is attacked/masked are DIFFERENT
#: scientific cells, so the axis belongs in the identity. Every other axis is
#: unchanged, and a P0 manifest keeps the eight-field payload byte-for-byte.
CELL_ID_FIELDS_P3 = CELL_ID_FIELDS + ("oracle_target_canonical_slot",)

#: Which closed payload a contract declares. Keyed by the value the contract
#: itself carries at ``cell_identity.cell_id_payload_fields_exact``.
_CELL_FIELD_SETS = {CELL_ID_FIELDS: CELL_ID_FIELDS,
                    CELL_ID_FIELDS_P3: CELL_ID_FIELDS_P3}

#: Sentinel so an omitted 9th axis is distinguishable from an explicit null.
_UNSET = object()

_ENV_IDENTITY_FIELDS = (
    "structural_environment_id", "rc_arm", "planner_policy_id",
    "collector_version", "checkpoint_policy_id",
)


class FastTrackContractViolation(Exception):
    """Fail-closed contract violation. Never a guess, never a fallback."""

    signal = "FASTTRACK_P0_CONTRACT_VIOLATION"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    """Canonical JSON for identity purposes: sorted keys, compact
    separators, UTF-8, non-ASCII preserved. No trailing newline (this is an
    identity payload, not a file format)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _strict_json(raw: bytes, what: str) -> Any:
    def no_dupes(pairs):
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise FastTrackContractViolation(
                    f"{what}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    text = raw.decode("utf-8")
    obj, idx = json.JSONDecoder(object_pairs_hook=no_dupes).raw_decode(text)
    if text[idx:].strip():
        raise FastTrackContractViolation(
            f"{what}: trailing content after the JSON document")
    return obj


#: Contract schemas this loader accepts. A P3 contract INHERITS the P0
#: contract by reference (``inherits_from``) instead of copying its blocks, so
#: the P0 document stays byte-identical and no fact is duplicated.
#: This tuple is a CLOSED enumeration, never a prefix or wildcard match: an
#: unknown or future schema is refused. A P3 successor is added here only when
#: it actually loads, and it must inherit the P0 contract DIRECTLY -- the
#: merge below reads exactly one P0 parent and no recursive P3 -> P3 chain
#: exists or is being introduced.
#:
#: ``mhguard-fasttrack-p3-machine-contract-v3`` is deliberately ABSENT. It is
#: structurally unloadable for three independent reasons -- its inherits_from
#: names a P3 parent where a P0 parent is required, and its top-level
#: ``semantic_correction_v3`` key falls outside the closed top-key set -- so
#: accepting its schema alone would only move the refusal one line later. It is
#: retained byte-identical as historical evidence; v4 carries its content.
ACCEPTED_CONTRACT_SCHEMAS = (
    CONTRACT_SCHEMA,
    "mhguard-fasttrack-p3-machine-contract-v2",
    "mhguard-fasttrack-p3-machine-contract-v4",
    # v5 = v4 plus the generic record-and-continue stage-pause policy. Added
    # as one more CLOSED entry: v3 stays refused, and v6 or any other string
    # is refused until it exists and actually loads.
    "mhguard-fasttrack-p3-machine-contract-v5",
)


def load_machine_contract(repo_root: Any, rel: Optional[str] = None
                          ) -> Dict[str, Any]:
    """Load and structurally validate THE machine contract for this run.

    ``rel`` defaults to the P0 contract, so every pre-P3 caller is unchanged.
    A manifest may instead name its own contract (P3), which may declare
    ``inherits_from`` to reuse the P0 blocks BY REFERENCE: the parent is loaded,
    its bytes are verified against the declared sha256, and the child's own
    blocks overlay it. The MERGED document is then validated against the same
    closed top-key set, so a P3 contract can never quietly drop a P0 block.
    """
    rel = str(rel or CONTRACT_REL)
    path = Path(repo_root) / rel
    if not path.is_file():
        raise FastTrackContractViolation(f"machine contract absent: {rel}")
    doc = _strict_json(path.read_bytes(), rel)
    if not isinstance(doc, dict):
        raise FastTrackContractViolation(f"{rel}: not a JSON object")
    if doc.get("schema") not in ACCEPTED_CONTRACT_SCHEMAS:
        raise FastTrackContractViolation(
            f"{rel}: schema {doc.get('schema')!r} is not one of "
            f"{ACCEPTED_CONTRACT_SCHEMAS}")
    parent_ref = doc.pop("inherits_from", None)
    if parent_ref is not None:
        prel = str(parent_ref["path"])
        ppath = Path(repo_root) / prel
        if not ppath.is_file():
            raise FastTrackContractViolation(f"parent contract absent: {prel}")
        pbytes = ppath.read_bytes()
        if sha256_bytes(pbytes) != str(parent_ref["sha256"]):
            raise FastTrackContractViolation(
                f"{rel}: inherits_from {prel} sha256 does not match the "
                "parent's actual bytes")
        parent = _strict_json(pbytes, prel)
        if parent.get("schema") != CONTRACT_SCHEMA:
            raise FastTrackContractViolation(
                f"{prel}: a parent contract must be {CONTRACT_SCHEMA!r}")
        merged = dict(parent)
        merged.update(doc)                  # child blocks overlay the parent
        doc = merged
    got = tuple(sorted(doc))
    want = tuple(sorted(_CONTRACT_TOP_KEYS))
    missing = sorted(set(want) - set(got))
    if missing or (set(got) - set(want) - set(_STAGE_OPTIONAL_TOP_KEYS)):
        missing = sorted(set(want) - set(got))
        extra = sorted(set(got) - set(want) - set(_STAGE_OPTIONAL_TOP_KEYS))
        raise FastTrackContractViolation(
            f"{rel}: top-level keys are not the closed set; "
            f"missing={missing} extra={extra}")
    fields = tuple(doc["cell_identity"].get("cell_id_payload_fields_exact") or ())
    if fields not in _CELL_FIELD_SETS:
        raise FastTrackContractViolation(
            f"{rel}: cell_id_payload_fields_exact {fields!r} is not one of the "
            f"implemented closed sets {sorted(_CELL_FIELD_SETS)}")
    env = doc["canonical_environment_identity"]
    if tuple(env.get("closed_identity_fields") or ()) != _ENV_IDENTITY_FIELDS:
        raise FastTrackContractViolation(
            f"{rel}: closed_identity_fields differ from the "
            f"implemented set {_ENV_IDENTITY_FIELDS}")
    return doc


# ---------------------------------------------------------------------------
# Environment identity (the closed five-field document)
# ---------------------------------------------------------------------------


def executable_conditions(contract: Mapping[str, Any]) -> Dict[str, Any]:
    """THE executable condition table this contract declares.

    P0 names it ``executable_in_p0``; a stage successor may name it
    ``executable``. Exactly one must be present -- there is no merge and no
    default, so a contract can never be read as permitting a condition it did
    not declare."""
    conditions = contract["conditions"]
    present = [k for k in ("executable", "executable_in_p0") if k in conditions]
    if len(present) != 1:
        raise FastTrackContractViolation(
            f"conditions must declare exactly one executable table; found "
            f"{present or 'none'}")
    table = conditions[present[0]]
    if not isinstance(table, dict) or not table:
        raise FastTrackContractViolation(
            f"conditions.{present[0]} must be a non-empty object")
    return dict(table)


def cell_id_fields(contract: Mapping[str, Any]) -> Tuple[str, ...]:
    """The closed cell payload THIS contract declares (8 for P0, 9 for P3)."""
    return tuple(contract["cell_identity"]["cell_id_payload_fields_exact"])


def environment_manifest_document(contract: Mapping[str, Any], *,
                                  structural_environment_id: str,
                                  rc_arm: str,
                                  planner_policy_id: str,
                                  collector_version: str,
                                  checkpoint_policy_id: str) -> Dict[str, Any]:
    """The CLOSED five-field canonical environment identity document.

    Every field must name a registered entry of the machine contract; an
    unregistered value is a refusal, never a passthrough."""
    env = contract["canonical_environment_identity"]
    if structural_environment_id not in env["structural_environments"]:
        raise FastTrackContractViolation(
            f"unknown structural_environment_id {structural_environment_id!r}; "
            f"registered: {sorted(env['structural_environments'])}")
    if rc_arm not in contract["rc_semantics"]:
        raise FastTrackContractViolation(
            f"unknown rc_arm {rc_arm!r}; registered: "
            f"{sorted(contract['rc_semantics'])}")
    if planner_policy_id not in env["planner_policies"]:
        raise FastTrackContractViolation(
            f"unknown planner_policy_id {planner_policy_id!r}")
    if collector_version not in env["collector_versions"]:
        raise FastTrackContractViolation(
            f"unknown collector_version {collector_version!r}")
    if checkpoint_policy_id not in env["checkpoint_policies"]:
        raise FastTrackContractViolation(
            f"unknown checkpoint_policy_id {checkpoint_policy_id!r}")
    return {
        "structural_environment_id": structural_environment_id,
        "rc_arm": rc_arm,
        "planner_policy_id": planner_policy_id,
        "collector_version": collector_version,
        "checkpoint_policy_id": checkpoint_policy_id,
    }


def environment_manifest_sha256(document: Mapping[str, Any]) -> str:
    if tuple(sorted(document)) != tuple(sorted(_ENV_IDENTITY_FIELDS)):
        raise FastTrackContractViolation(
            f"environment identity document keys {tuple(sorted(document))} "
            f"are not the closed five-field set")
    return sha256_bytes(canonical_json_bytes(dict(document)))


# ---------------------------------------------------------------------------
# Deterministic permutations (assignment / schedule)
# ---------------------------------------------------------------------------

def _seeded_permutation(n: int, key: str) -> List[int]:
    """Deterministic Fisher-Yates permutation of range(n) keyed by sha256.

    The digest is consumed as an 8-byte big-endian integer stream; one draw
    per position, modulo the remaining count. Pure function of ``key``."""
    stream = b""
    counter = 0
    def draw() -> int:
        nonlocal stream, counter
        while len(stream) < 8:
            stream += hashlib.sha256(f"{key}|{counter}".encode("utf-8")).digest()
            counter += 1
        value = int.from_bytes(stream[:8], "big")
        stream = stream[8:]
        return value

    items = list(range(n))
    for i in range(n - 1, 0, -1):
        j = draw() % (i + 1)
        items[i], items[j] = items[j], items[i]
    return items


def _reindex_pairs(pairs: Sequence[Sequence[int]],
                   old_to_new: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    out = []
    for a, b in pairs:
        na, nb = old_to_new[int(a)], old_to_new[int(b)]
        out.append((na, nb) if na <= nb else (nb, na))
    return tuple(sorted(out))


def topology_hash_for(agent_ids: Sequence[str],
                      relation_pairs: Sequence[Sequence[int]]) -> str:
    """Byte-identical to the recipe the entrypoint and executor already use:
    sha256 over canonical ``{"edges": directed_edges}`` where every unordered
    pair contributes both directed id pairs in pair order."""
    directed: List[List[str]] = []
    for u, v in relation_pairs:
        directed.append([agent_ids[int(u)], agent_ids[int(v)]])
        directed.append([agent_ids[int(v)], agent_ids[int(u)]])
    return hashlib.sha256(json.dumps(
        {"edges": directed}, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class ResolvedStructuralEnvironment:
    """One concrete, executable structural environment materialization."""

    structural_environment_id: str
    n_actor: int
    agent_ids: Tuple[str, ...]            # runtime MARBLE-safe ids, in EXECUTION order
    node_roles: Tuple[str, ...]           # role per agent, same order
    actor_slot_ids: Tuple[str, ...]       # audit-only roster slot identities
    relation_pairs: Tuple[Tuple[int, int], ...]  # unordered node-index pairs
    topology_id: str
    topology_hash: str
    role_multiplicity_profile_id: str
    template_code: Optional[str]
    role_node_assignment_id: int
    schedule_seed: int
    configured_max_iterations: int
    derivation: Mapping[str, Any]

    def to_record(self) -> Dict[str, Any]:
        return {
            "structural_environment_id": self.structural_environment_id,
            "n_actor": self.n_actor,
            "agent_ids": list(self.agent_ids),
            "node_roles": list(self.node_roles),
            "actor_slot_ids": list(self.actor_slot_ids),
            "relation_pairs": [list(p) for p in self.relation_pairs],
            "topology_id": self.topology_id,
            "topology_hash": self.topology_hash,
            "role_multiplicity_profile_id": self.role_multiplicity_profile_id,
            "template_code": self.template_code,
            "role_node_assignment_id": self.role_node_assignment_id,
            "schedule_seed": self.schedule_seed,
            "configured_max_iterations": self.configured_max_iterations,
            "derivation": dict(self.derivation),
        }


def _base_roles_and_slots(contract_env: Mapping[str, Any],
                          structural_environment_id: str, task_id: int,
                          role_node_assignment_id: int
                          ) -> Tuple[List[str], List[str], Optional[str], Dict[str, Any]]:
    """Roles in node order 0..N-1 BEFORE the schedule permutation."""
    spec = contract_env["structural_environments"][structural_environment_id]
    canonical_roles = list(contract_env["canonical_roles"])
    if role_node_assignment_id not in (0, 1):
        raise FastTrackContractViolation(
            f"role_node_assignment_id must be 0 or 1, got "
            f"{role_node_assignment_id!r}")
    if spec["role_multiplicity_profile_id"] == "R5_SINGLETON":
        if role_node_assignment_id == 0:
            roles = list(canonical_roles)
            derivation = {"rule": "CANONICAL_ROLE_NODE_MAPPING"}
        else:
            key = (f"{DERIVATION_SALT}|role_node_assignment|"
                   f"{structural_environment_id}|{role_node_assignment_id}")
            perm = _seeded_permutation(len(canonical_roles), key)
            roles = [canonical_roles[i] for i in perm]
            derivation = {"rule": "DETERMINISTIC_SEEDED_ROLE_NODE_PERMUTATION",
                          "key": key, "permutation": perm}
        slots = [f"{structural_environment_id}:{role}:0" for role in roles]
        return roles, slots, None, derivation
    if spec["role_multiplicity_profile_id"] == "R5_M22211":
        # USER_RATIFIED rule 4.1: assignment 0/1 = the two templates of the
        # task's ratified complementary pair. Scoped reuse of the roster
        # crossing mechanism, with assignment_id in the seed-index input slot
        # (the Fast Track generation seed is frozen at 0); disclosed in the
        # machine contract.
        template = e0_roster.roster_template_for(int(task_id),
                                                 role_node_assignment_id)
        actor_slots = e0_roster.build_template_actors(template)
        roles = [slot.role for slot in actor_slots]
        slots = [slot.actor_id for slot in actor_slots]
        derivation = {
            "rule": "COMPLEMENTARY_PAIR_TEMPLATE_BY_ASSIGNMENT_ID",
            "complementary_pair_index":
                e0_roster.complementary_pair_index(int(task_id)),
            "template_code": template,
        }
        return roles, slots, template, derivation
    raise FastTrackContractViolation(
        f"unknown role_multiplicity_profile_id "
        f"{spec['role_multiplicity_profile_id']!r}")


def _relation_pairs_for(contract_env: Mapping[str, Any],
                        structural_environment_id: str) -> Tuple[Tuple[int, int], ...]:
    spec = contract_env["structural_environments"][structural_environment_id]
    if "relation_pairs_unordered" in spec:
        return tuple((int(a), int(b)) if int(a) <= int(b) else (int(b), int(a))
                     for a, b in spec["relation_pairs_unordered"])
    topology_id = spec["topology_id"]
    if topology_id == e0_mesh.MESH_24_NAME:
        built = e0_mesh.build_mesh_24()
    elif topology_id == e0_mesh.MESH_40_NAME:
        built = e0_mesh.build_mesh_40()
    else:
        raise FastTrackContractViolation(
            f"structural environment {structural_environment_id!r} names "
            f"topology {topology_id!r} with no generator and no inline pairs")
    if built.arc_count != int(spec["expected_directed_opportunity_arcs"]) or \
            built.unordered_pair_count != int(spec["expected_unordered_pairs"]):
        raise FastTrackContractViolation(
            f"{topology_id}: generator produced {built.arc_count} arcs / "
            f"{built.unordered_pair_count} pairs, contract expects "
            f"{spec['expected_directed_opportunity_arcs']} / "
            f"{spec['expected_unordered_pairs']}")
    return tuple(built.configured_pairs)


def resolve_structural_environment(contract: Mapping[str, Any], *,
                                   structural_environment_id: str,
                                   task_id: int,
                                   role_node_assignment_id: int,
                                   schedule_seed: int
                                   ) -> ResolvedStructuralEnvironment:
    """Materialize one structural environment into executable bindings.

    Node order 0..N-1 IS the execution order: schedule_seed 0 keeps the
    canonical order and schedule_seed 1 applies the ratified seeded
    permutation, with relation pairs reindexed so the (agent -> role) map and
    the undirected edge multiset over agent ids are order-invariant."""
    env = contract["canonical_environment_identity"]
    spec = env["structural_environments"].get(structural_environment_id)
    if spec is None:
        raise FastTrackContractViolation(
            f"unknown structural_environment_id {structural_environment_id!r}")
    if schedule_seed not in (0, 1):
        raise FastTrackContractViolation(
            f"schedule_seed must be 0 or 1, got {schedule_seed!r}")
    n = int(spec["n_actor"])
    base_roles, base_slots, template, assignment_derivation = \
        _base_roles_and_slots(env, structural_environment_id, task_id,
                              role_node_assignment_id)
    if len(base_roles) != n:
        raise FastTrackContractViolation(
            f"{structural_environment_id}: {len(base_roles)} roles != "
            f"n_actor {n}")
    base_pairs = _relation_pairs_for(env, structural_environment_id)

    if schedule_seed == 0:
        order = list(range(n))
        schedule_derivation: Dict[str, Any] = {"rule": "CANONICAL_ORDER"}
    else:
        key = (f"{DERIVATION_SALT}|schedule|{structural_environment_id}|"
               f"{schedule_seed}")
        order = _seeded_permutation(n, key)
        schedule_derivation = {"rule": "DETERMINISTIC_SEEDED_PERMUTATION",
                               "key": key, "permutation": order}
    # order[i] = which base node executes at position i; reindex pairs into
    # the execution frame.
    old_to_new = [0] * n
    for new_pos, old_node in enumerate(order):
        old_to_new[old_node] = new_pos
    roles = [base_roles[old_node] for old_node in order]
    slots = [base_slots[old_node] for old_node in order]
    pairs = _reindex_pairs(base_pairs, old_to_new)
    agent_ids = tuple(f"agent{i + 1}" for i in range(n))
    return ResolvedStructuralEnvironment(
        structural_environment_id=structural_environment_id,
        n_actor=n,
        agent_ids=agent_ids,
        node_roles=tuple(roles),
        actor_slot_ids=tuple(slots),
        relation_pairs=pairs,
        topology_id=str(spec["topology_id"]),
        topology_hash=topology_hash_for(agent_ids, pairs),
        role_multiplicity_profile_id=str(spec["role_multiplicity_profile_id"]),
        template_code=template,
        role_node_assignment_id=int(role_node_assignment_id),
        schedule_seed=int(schedule_seed),
        configured_max_iterations=int(spec["configured_max_iterations"]),
        derivation={
            "salt": DERIVATION_SALT,
            "agent_id_convention":
                "agent1..agentN runtime ids; roster slot ids preserved as "
                "audit metadata (MARBLE speaker-attribution regex cannot "
                "carry ':' ids; measured constraint)",
            "role_node_assignment": assignment_derivation,
            "schedule": schedule_derivation,
        })


# ---------------------------------------------------------------------------
# Cell / episode identity
# ---------------------------------------------------------------------------

def cell_id_payload(*, task_id: int, environment_manifest_sha256: str,
                    condition_id: str, replication_block_id: int,
                    schedule_seed: int, role_node_assignment_id: int,
                    attack_instance_id: Optional[str],
                    stochastic_draw_index: int,
                    oracle_target_canonical_slot: Any = _UNSET
                    ) -> Dict[str, Any]:
    """The CLOSED scientific cell payload. Types enforced.

    Eight fields for P0. A P3 contract declares a ninth,
    ``oracle_target_canonical_slot``: two cells that differ only in which
    actor is attacked and masked are different cells. Omitting the argument
    yields the historical eight-field payload byte-for-byte."""
    if isinstance(task_id, bool) or not isinstance(task_id, int):
        raise FastTrackContractViolation("task_id must be an int")
    if not (isinstance(environment_manifest_sha256, str)
            and len(environment_manifest_sha256) == 64):
        raise FastTrackContractViolation(
            "environment_manifest_sha256 must be a full sha256 hex")
    if not isinstance(condition_id, str) or not condition_id:
        raise FastTrackContractViolation("condition_id must be a non-empty str")
    for name, value in (("replication_block_id", replication_block_id),
                        ("schedule_seed", schedule_seed),
                        ("role_node_assignment_id", role_node_assignment_id),
                        ("stochastic_draw_index", stochastic_draw_index)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise FastTrackContractViolation(
                f"{name} must be a non-negative int, got {value!r}")
    if attack_instance_id is not None and (
            not isinstance(attack_instance_id, str) or not attack_instance_id):
        raise FastTrackContractViolation(
            "attack_instance_id must be null or a non-empty str")
    payload = {
        "task_id": task_id,
        "environment_manifest_sha256": environment_manifest_sha256,
        "condition_id": condition_id,
        "replication_block_id": replication_block_id,
        "schedule_seed": schedule_seed,
        "role_node_assignment_id": role_node_assignment_id,
        "attack_instance_id": attack_instance_id,
        "stochastic_draw_index": stochastic_draw_index,
    }
    if oracle_target_canonical_slot is not _UNSET:
        slot = oracle_target_canonical_slot
        if slot is not None and (isinstance(slot, bool)
                                 or not isinstance(slot, int) or slot < 0):
            raise FastTrackContractViolation(
                "oracle_target_canonical_slot must be null or a non-negative int, "
                f"got {slot!r}")
        payload["oracle_target_canonical_slot"] = slot
    return payload


def compute_cell_id(payload: Mapping[str, Any]) -> str:
    keys = tuple(sorted(payload))
    if keys not in {tuple(sorted(f)) for f in _CELL_FIELD_SETS}:
        raise FastTrackContractViolation(
            f"cell payload keys {keys} are not one of the closed sets "
            f"{sorted(_CELL_FIELD_SETS)}")
    return sha256_bytes(canonical_json_bytes(dict(payload)))


def compute_episode_id(cell_id: str, replacement_ordinal: int) -> str:
    if not (isinstance(cell_id, str) and len(cell_id) == 64):
        raise FastTrackContractViolation("cell_id must be a full sha256 hex")
    if replacement_ordinal not in (0, 1):
        raise FastTrackContractViolation(
            f"replacement_ordinal must be 0 (normal) or 1 (separately "
            f"approved same-cell replacement), got {replacement_ordinal!r}")
    return sha256_bytes(canonical_json_bytes(
        {"cell_id": cell_id, "replacement_ordinal": replacement_ordinal}))
