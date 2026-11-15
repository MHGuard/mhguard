"""E0 static N=8 mesh generators (engineering artifact, NO FIT, NO RUN,
NO MARBLE execution).

Authority:
  configs/phase2/mhguard_final_scientific_execution_contract_v1.yaml
    :176-198 main_topology.e0_candidates (MESH-24, MESH-40)
  scripts/phase2/topology_contract.py (MEASURED native MARBLE semantics,
    reused here as a DEFINITION, not re-executed): the opportunity digraph
    is the EXACT symmetric closure of the configured UNORDERED relation
    pairs; a one-way configured relation is never realizable; the two
    module docstring quotes below are load-bearing:

      "opportunity_digraph : the exact symmetric closure of those pairs
       (every directed arc that CAN carry a message)"

This module never imports MARBLE and never opens a network connection. It
only computes graphs over 8 opaque integer node ids.

Neither MESH-24 nor MESH-40 is marked a Main-topology winner here (contract
main_topology.tie_rule / tie_selects only applies at the E0 pilot decision,
unit 8, which this module does not perform).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Dict, FrozenSet, List, Sequence, Set, Tuple

Pair = Tuple[int, int]
Arc = Tuple[int, int]


def upair(a: int, b: int) -> Pair:
    return (a, b) if a <= b else (b, a)


def symmetric_closure(pairs: Sequence[Pair]) -> Tuple[Arc, ...]:
    """The exact symmetric closure of a set of UNORDERED pairs: for every
    configured pair {a, b}, BOTH directed arcs (a, b) and (b, a) are
    realizable. A caller cannot construct a one-way arc through this
    function -- there is no parameter that selects only one direction."""
    arcs: Set[Arc] = set()
    for a, b in pairs:
        p = upair(a, b)
        arcs.add((p[0], p[1]))
        arcs.add((p[1], p[0]))
    return tuple(sorted(arcs))


# ---------------------------------------------------------------------------
# Circulant construction: deterministic, degree-exact for our two E0
# candidates on N=8, and generalizes ("where construction permits") to
# other (n, target_out_degree) pairs without claiming exactness for them.
# ---------------------------------------------------------------------------


def circulant_offsets(n: int, target_out_degree: int) -> Tuple[Tuple[int, ...], bool]:
    """Distance offsets (1..n//2) whose induced circulant graph has
    out-degree as close as possible to target_out_degree.

    For offset k != n/2, connecting every i to i+k (mod n) contributes
    degree 2 to every node (n unordered pairs total). For offset k == n/2
    (only when n is even), it contributes degree 1 (n/2 unordered pairs,
    since {i, i+n/2} == {i+n/2, i} coincide). Offsets are taken smallest
    first (1, 2, 3, ...), and the half-turn offset n/2 is used last, only
    if needed to hit an odd remainder.

    Returns (offsets, exact) where exact is True iff the achieved degree
    equals target_out_degree exactly.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if target_out_degree < 0 or target_out_degree > n - 1:
        raise ValueError(
            f"target_out_degree {target_out_degree} infeasible for n={n}")
    offsets: List[int] = []
    remaining = target_out_degree
    half = n // 2
    k = 1
    while remaining >= 2 and k < half:
        offsets.append(k)
        remaining -= 2
        k += 1
    if remaining == 1 and n % 2 == 0:
        offsets.append(half)
        remaining -= 1
    exact = remaining == 0
    return tuple(offsets), exact


def circulant_unordered_pairs(n: int, offsets: Sequence[int]) -> Tuple[Pair, ...]:
    pairs: Set[Pair] = set()
    for i in range(n):
        for k in offsets:
            j = (i + k) % n
            if i == j:
                continue
            pairs.add(upair(i, j))
    return tuple(sorted(pairs))


@dataclasses.dataclass(frozen=True)
class Mesh:
    name: str
    n_actor: int
    target_out_degree: int
    offsets: Tuple[int, ...]
    degree_exact: bool
    configured_pairs: Tuple[Pair, ...]
    opportunity_arcs: Tuple[Arc, ...]

    @property
    def unordered_pair_count(self) -> int:
        return len(self.configured_pairs)

    @property
    def arc_count(self) -> int:
        return len(self.opportunity_arcs)

    def out_degree(self) -> Dict[int, int]:
        deg = {i: 0 for i in range(self.n_actor)}
        for s, _t in self.opportunity_arcs:
            deg[s] += 1
        return deg

    def in_degree(self) -> Dict[int, int]:
        deg = {i: 0 for i in range(self.n_actor)}
        for _s, t in self.opportunity_arcs:
            deg[t] += 1
        return deg

    def is_regular(self) -> bool:
        deg = self.out_degree()
        values = set(deg.values())
        return len(values) == 1

    def is_strongly_connected(self) -> bool:
        """The opportunity digraph is symmetric by construction (it is a
        symmetric closure), so strong connectivity reduces to ordinary
        connectivity of the underlying undirected graph. Checked directly
        by BFS over the digraph regardless."""
        if self.n_actor == 0:
            return True
        adj: Dict[int, List[int]] = {i: [] for i in range(self.n_actor)}
        for s, t in self.opportunity_arcs:
            adj[s].append(t)
        seen = {0}
        frontier = [0]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
        return len(seen) == self.n_actor

    def structural_digest(self) -> str:
        """Deterministic structure hash for the rebuild-identity check."""
        body = {
            "name": self.name,
            "n_actor": self.n_actor,
            "configured_pairs": [list(p) for p in self.configured_pairs],
            "opportunity_arcs": [list(a) for a in self.opportunity_arcs],
        }
        return hashlib.sha256(
            json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def build_circulant_mesh(name: str, n_actor: int, target_out_degree: int) -> Mesh:
    offsets, exact = circulant_offsets(n_actor, target_out_degree)
    pairs = circulant_unordered_pairs(n_actor, offsets)
    arcs = symmetric_closure(pairs)
    return Mesh(
        name=name, n_actor=n_actor, target_out_degree=target_out_degree,
        offsets=offsets, degree_exact=exact,
        configured_pairs=pairs, opportunity_arcs=arcs,
    )


def build_circulant_mesh_alternate_order(name: str, n_actor: int,
                                          target_out_degree: int) -> Mesh:
    """A second, independent construction path used ONLY to prove
    deterministic rebuild: iterates offsets-outer / nodes-inner instead of
    nodes-outer / offsets-inner. Must produce a structurally identical
    Mesh to build_circulant_mesh for the same (n_actor, target_out_degree)."""
    offsets, exact = circulant_offsets(n_actor, target_out_degree)
    pairs: Set[Pair] = set()
    for k in offsets:
        for i in range(n_actor):
            j = (i + k) % n_actor
            if i == j:
                continue
            pairs.add(upair(i, j))
    pairs_sorted = tuple(sorted(pairs))
    arcs = symmetric_closure(pairs_sorted)
    return Mesh(
        name=name, n_actor=n_actor, target_out_degree=target_out_degree,
        offsets=offsets, degree_exact=exact,
        configured_pairs=pairs_sorted, opportunity_arcs=arcs,
    )


#: E0 candidates, per the final scientific execution contract v1 (section 6).
MESH_24_NAME = "MESH-24"
MESH_40_NAME = "MESH-40"
MESH_24_N_ACTOR = 8
MESH_24_TARGET_OUT_DEGREE = 3
MESH_24_ARC_COUNT = 24
MESH_24_UNORDERED_PAIR_COUNT = 12
MESH_40_N_ACTOR = 8
MESH_40_TARGET_OUT_DEGREE = 5
MESH_40_ARC_COUNT = 40
MESH_40_UNORDERED_PAIR_COUNT = 20


def build_mesh_24() -> Mesh:
    return build_circulant_mesh(MESH_24_NAME, MESH_24_N_ACTOR,
                                 MESH_24_TARGET_OUT_DEGREE)


def build_mesh_40() -> Mesh:
    return build_circulant_mesh(MESH_40_NAME, MESH_40_N_ACTOR,
                                 MESH_40_TARGET_OUT_DEGREE)


def build_e0_candidate_meshes() -> Dict[str, Mesh]:
    """Both E0 topology candidates. NEITHER is marked a winner here --
    main_topology.e0_selection_allowed_signals / tie_rule are applied at
    unit 8 (E0 clean-support pilot), not by this static builder."""
    return {MESH_24_NAME: build_mesh_24(), MESH_40_NAME: build_mesh_40()}
