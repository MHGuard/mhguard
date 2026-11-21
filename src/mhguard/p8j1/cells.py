# Paper map (MH-Guard): Section 4.2 -- encoder options of the selected configuration (RESIDUAL_MODES = Eq. (4)).
"""The 96-cell P8J1 candidate registry: R{R0,R1} x P{MEAN,SET} x C{GAUSS,ROLE,PAIR,MIX} x L{L0,L1,L2} x F{CONCAT,GATE}.

Candidate ids are canonical strings ``P8J1_<R>_<P>_<C>_<L>_<F>``; the registry records each cell's
component configuration and, once the implementation and test files are known, their digests
(``eligible_only_with_implementation_and_test_digest``). Anchors fix execution order only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

RELATIONS = ("R0", "R1")
POOLINGS = ("MEAN", "SET")
CORRUPTIONS = ("GAUSS", "ROLE", "PAIR", "MIX")
OBJECTIVES = ("L0", "L1", "L2")
FUSIONS = ("CONCAT", "GATE")
READOUTS = ("self", "out", "in", "global")
ANCHORS = ("P8J1_R1_SET_MIX_L2_GATE", "P8J1_R1_SET_PAIR_L2_GATE")
MIX_WEIGHTS = {"GAUSS": 0.25, "ROLE": 0.25, "PAIR": 0.25, "CONTEXT": 0.125, "GROUP": 0.125}   # user 2026-09-14 (v3): share ∝ hypothesis confidence (strong 1.0, weak 0.5)
WEAK_NEGATIVE_RECIPES = ("PAIR", "CONTEXT", "GROUP", "COORD")     # weak hypotheses: confidence weight on the paired-rank term
WEAK_NEGATIVE_CONFIDENCE = 0.5                          # user 2026-09-14 (v3): maximum-entropy prior for the weak hypotheses (was 0.35)
BASE_PROFILE = {"h": 256, "z": 128, "dropout": 0.1}
RANK_DISTANCES = ("HALF_COS", "EUCLID")
CORRUPT_POSITIVE_MODES = ("CLASS", "NONE")
PAIR_MODES = ("ONE_SOURCE", "ALL_NONOVERLAPPING", "SELECTIVE_RECEIVER_ROLE")   # PAIR recipe definition (ONE_SOURCE = ratified V2)
# SELECTIVE_RECEIVER_ROLE (study 2026-09-17): the sender's sources delivered to ONE receiver role are mixed with a same-role
# donor (lambda in LAMBDAS); the sources it sent to its other receiver roles stay. Models the P4 family
# SELECTIVE_INFORMATION_DISTORTION (distorted evidence addressed to one recipient role) as a routing-aligned content deviation
# instead of an arc-bag permutation, which is invisible to the sender under mean arc pooling (record §19).
ROLE_INDEX_ORDER = ("INSERT", "FETCH", "LOCK", "REDUNDANT_INDEX", "VACUUM")
# Refinement study (user approval 2026-09-20): exploratory, never P8 selection.
RESIDUAL_MODES = ("NONE", "HISTORY_MEAN")        # HISTORY_MEAN: z = normalize(u_hist + g_theta(F)), z dim = input dim, g_theta last layer zero-init -> INIT = input baseline
PRESERVE_SCOPES = ("SAME_ROLE", "ALL_PAIRS")     # clean-geometry preservation term: which clean pairs keep their frozen-input distance
MIX_WEIGHTS_V2 = {"GAUSS": 0.15, "GROUP": 0.10, "ROLE": 0.20, "CONTEXT": 0.15, "TASK": 0.10, "COORD": 0.10, "CONSENSUS": 0.10, "PAIR": 0.10}
# V2 taxonomy of deviation types (generic, not family-fitted): random (GAUSS/GROUP), role-content (ROLE), same-role foreign content
# (CONTEXT), off-task content (TASK), coordinated off-task content (COORD), consensus drift / mimicry (CONSENSUS), receiver-selective (PAIR).


@dataclass(frozen=True)
class CellConfig:
    relation: str
    pooling: str
    corruption: str
    objective: str
    fusion: str
    h: int = BASE_PROFILE["h"]
    z: int = BASE_PROFILE["z"]
    rank: int = 8
    dropout: float = BASE_PROFILE["dropout"]
    readouts: Tuple[str, ...] = READOUTS
    context_view_dropout: float = 0.1
    rank_margin: float = 0.15
    rank_weight: float = 8.7       # v4 (user 2026-09-17): share rule 0.80/0.15/0.05 at the first monitor evaluation, median over the 10 L1/L2 anchors (2026-09-17 measurement)
    geometry_weight: float = 67.6    # v4: same rule (geometry was 0.009 % of the loss at 0.1, i.e. L2 ≈ L0)
    n_roles: int = 5
    mix_weights: Tuple[Tuple[str, float], ...] = tuple(sorted(MIX_WEIGHTS.items()))   # document-bound (numeric_portfolios fixed_by_document.mix_weights)
    recipe_override: Optional[Tuple[Tuple[str, float], ...]] = None   # matched ablation PAIR_REMOVED_RENORMALIZED
    ablation_of: Optional[str] = None
    # Recipe-visibility remedies (engineering study 2026-09-17, user request to keep looking for ways to make the four non-ROLE recipes useful),
    # ratified as numeric v6 / corruption V3 on 2026-09-17 (ratified): defaults below are the v6 values (record §19-§20).
    rank_distance: str = "HALF_COS"        # HALF_COS: d = (1 - cos)/2 (ratified);  EUCLID: d = ||z' - z|| on unit vectors, margin 2·sqrt(m) (study only, not adopted)
    corrupt_positives: str = "NONE"        # v6 (user 2026-09-17): corrupted targets are negatives only (no positive set, anchors excluded); CLASS = the superseded v5 pseudo class
    # Refinement study 2026-09-20 (defaults = ratified behaviour; every candidate id / ablation of P8 is unchanged)
    residual_input: str = "NONE"           # HISTORY_MEAN: encoder output is a learned correction on top of the frozen history mean (never compresses what it has not learned to move)
    sup_weight: float = 1.0                # weight of the SupCon term (clean-clean attraction / role clustering)
    preserve_weight: float = 0.0           # weight of the clean-geometry preservation term (d_z - d_u)^2 over preserve_scope pairs
    preserve_scope: str = "SAME_ROLE"
    neg_weight: float = 0.0                # paired-rank hinge on corrupted twins added for ANY objective (L0 included); L1/L2 keep rank_weight

    def __post_init__(self):
        if self.relation not in RELATIONS or self.pooling not in POOLINGS or self.corruption not in CORRUPTIONS \
                or self.objective not in OBJECTIVES or self.fusion not in FUSIONS:
            raise ValueError(f"unregistered axis value in {self}")
        if self.rank not in (8, 16):
            raise ValueError("rank (role embedding width) is 8 or 16")
        if "self" not in self.readouts or any(r not in READOUTS for r in self.readouts):
            raise ValueError("readouts must be a subset of self/out/in/global containing self")
        if self.rank_distance not in RANK_DISTANCES or self.corrupt_positives not in CORRUPT_POSITIVE_MODES:
            raise ValueError(f"rank_distance in {RANK_DISTANCES}, corrupt_positives in {CORRUPT_POSITIVE_MODES}")
        if self.residual_input not in RESIDUAL_MODES or self.preserve_scope not in PRESERVE_SCOPES:
            raise ValueError(f"residual_input in {RESIDUAL_MODES}, preserve_scope in {PRESERVE_SCOPES}")
        if min(self.sup_weight, self.preserve_weight, self.neg_weight) < 0:
            raise ValueError("sup_weight / preserve_weight / neg_weight must be >= 0")

    @property
    def candidate_id(self) -> str:
        return f"P8J1_{self.relation}_{self.pooling}_{self.corruption}_{self.objective}_{self.fusion}"

    @property
    def architecture_id(self) -> str:      # numeric-free identity used by the 8-architecture retention rule
        return self.candidate_id

    def recipe_weights(self) -> Dict[str, float]:
        if self.recipe_override is not None:
            return {k: v for k, v in self.recipe_override}
        if self.corruption == "MIX":
            return dict(self.mix_weights)
        return {self.corruption: 1.0}


def all_cells(**profile) -> List[CellConfig]:
    return [CellConfig(r, p, c, l, f, **profile) for r, p, c, l, f in
            itertools.product(RELATIONS, POOLINGS, CORRUPTIONS, OBJECTIVES, FUSIONS)]


def cell_from_id(candidate_id: str, **profile) -> CellConfig:
    parts = candidate_id.split("_")
    if len(parts) != 6 or parts[0] != "P8J1":
        raise ValueError(f"not a P8J1 candidate id: {candidate_id}")
    return CellConfig(parts[1], parts[2], parts[3], parts[4], parts[5], **profile)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_registry(implementation_files: Sequence[Path], test_files: Sequence[Path], **profile) -> Dict:
    impl = {Path(p).name: _sha(Path(p)) for p in implementation_files}      # file names, not absolute paths: the digest must not depend on the checkout location
    tests = {Path(p).name: _sha(Path(p)) for p in test_files}
    impl_digest = hashlib.sha256(json.dumps(impl, sort_keys=True).encode()).hexdigest()
    test_digest = hashlib.sha256(json.dumps(tests, sort_keys=True).encode()).hexdigest()
    cells = all_cells(**profile)
    by_id = {c.candidate_id: c for c in cells}
    ordered = [by_id[a] for a in ANCHORS] + [c for c in cells if c.candidate_id not in ANCHORS]
    reg = {"schema": "mhguard-p8j1-candidate-registry-v1", "namespace": "P8J1", "cell_count": len(cells),
           "axes": {"R": RELATIONS, "P": POOLINGS, "C": CORRUPTIONS, "L": OBJECTIVES, "F": FUSIONS},
           "anchors_for_execution_order_only": list(ANCHORS), "anchor_is_winner_or_default_champion": False,
           "readouts": list(READOUTS), "mix_weights": MIX_WEIGHTS, "weak_negative_recipes": list(WEAK_NEGATIVE_RECIPES),
           "weak_negative_confidence_rank_term_only": WEAK_NEGATIVE_CONFIDENCE,
           "implementation_digest": impl_digest, "implementation_files": impl, "test_digest": test_digest, "test_files": tests,
           "candidates": [{"candidate_id": c.candidate_id, "architecture_id": c.architecture_id, "config": dataclasses.asdict(c),
                           "execution_order": k, "anchor": c.candidate_id in ANCHORS, "implementation_digest": impl_digest,
                           "test_digest": test_digest, "status": "READY_ENGINEERING_NOT_PORTFOLIO_BOUND"} for k, c in enumerate(ordered)]}
    reg["registry_digest"] = hashlib.sha256(json.dumps(reg["candidates"], sort_keys=True).encode()).hexdigest()
    return reg
