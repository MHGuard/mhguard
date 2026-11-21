# Paper map (MH-Guard): Section 4.3, Eq. (5) -- other-role mixing (recipe MIX) and the donor selection.
"""Synthetic corruption recipes on the source view (P8 formula §5).

One operation per clean-graph copy, 1–3 target actors; a changed source row changes every semantic
membership consistently (current / history / arc bags read the same rows).
GAUSS   x' = x + alpha ||x|| g_a, renormalised to ||x||, with ONE unit direction g_a per target actor shared by all of
        its rows (definition V2, 2026-09-17: per-row independent noise cancelled under history pooling — pooled cosine
        0.9993 at alpha .2 — and was never learned; one shared direction moves the pooled input, cos .85 at alpha .5).
ROLE    x' = normalize((1-lam) x + lam x_donor) ||x||, lam in {.2,.5,.8}, ONE donor per target actor from ANOTHER
        public role (this graph first, then the batch donor pool); author and public role unchanged.
PAIR    definition V3 (v6, 2026-09-17, SELECTIVE_RECEIVER_ROLE): the sender's sources delivered to ONE of its >= 2 receiver
        roles are mixed with one same-role donor (lambda in LAMBDAS); its sources to the other receiver roles, the arcs,
        author bags and delivery counts are unchanged; fewer than two receiver roles or no donor -> no-op, recorded, the
        actor is NOT marked positive. (V2 ONE_SOURCE / ALL_NONOVERLAPPING arc-bag swaps are invisible to the sender under
        mean arc pooling — record §19 — and remain selectable for engineering only.)
CONTEXT same-public-role donor mixing (one donor per target actor) on a fraction of the target's sources (weak).
GROUP   one shared weak residual direction injected into EVERY source of the targets (v6: group_source_fraction 1.0; weak
        through the confidence weight only).
MIX     .25 GAUSS + .25 ROLE + .25 PAIR + .125 CONTEXT + .125 GROUP (v3, 2026-09-14: share ∝ confidence).
Synthetic positives are assigned only to the sender of an actually changed source/arc.
Constants come from ``numeric_portfolios.json`` fixed_by_document (v3): alpha, CONTEXT/GROUP source fraction 0.5,
GROUP strength 1.0·alpha (its weakness is carried by the fraction and the confidence). Recorded on every CorruptionRecord.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from mhguard.view_v2.view_builder import AgentRoundGraphViewV2, Ragged

from .cells import PAIR_MODES, WEAK_NEGATIVE_RECIPES

RECIPES = ("GAUSS", "ROLE", "PAIR", "CONTEXT", "GROUP", "TASK", "COORD", "CONSENSUS", "ROLEDIR", "ANYDIR", "SAMEDIR", "COV", "SELFDIR", "ROLEMEAN", "BETWEEN")
# Role-mean recipes (2026-10-09, after the attack-subspace measurement: real attack displacements carry 27-40 % of their energy in the
# 4-d between-role-mean subspace, baseline 1 %): ROLEMEAN u -> the batch mean of ONE other public role (no donor utterance, only role
# centroids); BETWEEN u = normalised Gaussian combination of (other role mean - own role mean) over all other roles (a random direction
# inside the between-role subspace).  Both are label-free and depend on the roster's role centroids only.
# Direction study (user approval 2026-10-09), all with GAUSS's magnitude law x' = renorm(x + alpha ||x|| u), one unit direction u per target actor:
#   ANYDIR  u -> one donor row of ANY public role (other author);  SAMEDIR  u -> one donor row of the SAME public role (other author);
#   COV     u = normalised Gaussian combination of the batch's centred same-role rows (a sample of the empirical same-role covariance,
#           i.e. isotropic in the whitened space);  SELFDIR  u = normalised Gaussian combination of the actor's OWN centred rows (own information only).
# ROLEDIR (boundary study, user approval 2026-10-08): GAUSS's magnitude law (x' = x + alpha ||x|| u, renormalised) with the unit direction u
# pointing from the target actor's mean row towards ONE donor row of ANOTHER public role (so direction = ROLE recipe, magnitude = GAUSS).
# CONSENSUS (refinement study 2026-09-20, defined from the BEHAVIORAL_MIMIC family definition, not from D_dev): the target's rows drift
# toward the unit mean of the OTHER actors' current-round sources of the same checkpoint (history sources when the round is silent),
# x' = normalize((1-lam) x + lam c) ||x||.  Every other recipe pushes content away from the role; mimicry pulls it toward the group.
STRENGTH_SEMANTICS = {"GAUSS": "alpha", "GROUP": "alpha", "ROLEDIR": "alpha", "ANYDIR": "alpha", "SAMEDIR": "alpha", "COV": "alpha", "SELFDIR": "alpha", "ROLEMEAN": "alpha", "BETWEEN": "alpha", "ROLE": "lambda", "CONTEXT": "lambda", "PAIR": "lambda", "CONSENSUS": "lambda",
                      "TASK": "fraction", "COORD": "fraction"}   # recipe_strength[recipe] overrides that quantity; multiplier = curriculum factor
# On-manifold donor recipes (2026-09-17 study): random-direction noise is invariant under the trained encoder (cos(z,z') 0.999),
# only content from the data manifold moves z.  TASK  = a target's rows replaced (lambda 1) by same-role rows of ONE donor
# unit from ANOTHER task (off-topic content).  COORD = the same donor unit's rows substituted into 2-3 targets (coordinated
# foreign content, weak hypothesis).
CORRUPTION_DEFINITION = "V3_NEGATIVE_ONLY_SELECTIVE_20260917"   # v6 (user 2026-09-17): V2 coherence kept; PAIR = SELECTIVE_RECEIVER_ROLE; GROUP on every row. V1/V2 PAIR swaps stay selectable for engineering only
LAMBDAS = (0.2, 0.5, 0.8)
ENGINEERING_PLACEHOLDER = {"context_group_source_fraction": 0.5, "group_strength_times_alpha": 1.0,
                           "group_source_fraction": 1.0, "pair_mode": "SELECTIVE_RECEIVER_ROLE"}   # defaults = document values (v6); the driver passes the document's


MIN_EFFECTIVE_DELTA = 1e-7


@dataclass
class CorruptionRecord:
    recipe: str
    targets: Tuple[int, ...]                 # actor indices marked synthetic positive = actors with an ACTUAL input change (empty on no-op)
    candidates: Tuple[int, ...]              # actors drawn before eligibility
    changed_sources: Tuple[int, ...] = ()    # rows whose embedding actually changed
    swapped_arcs: Tuple[Tuple[int, int], ...] = ()
    no_op: bool = False
    reason: Optional[str] = None
    weak: bool = False
    params: Dict[str, float] = field(default_factory=dict)
    attempted_sources: Tuple[int, ...] = ()  # rows the recipe tried to change
    unchanged_actors: Tuple[int, ...] = ()   # candidates whose inputs did not change (never positives)
    max_abs_delta: float = 0.0

    @property
    def effective(self) -> bool:
        return not self.no_op and bool(self.targets)


@dataclass(frozen=True)
class DonorPool:
    """Batch-level donor vectors keyed by public role index, with provenance (unit id, author actor, source row) so that a
    target never receives its own source or an identical embedding as a donor."""
    vectors_by_role: Dict[int, torch.Tensor]
    provenance_by_role: Dict[int, Tuple[Tuple[str, int, int], ...]]

    @staticmethod
    def from_views(views: Sequence[AgentRoundGraphViewV2]) -> "DonorPool":
        by: Dict[int, List[torch.Tensor]] = {}
        prov: Dict[int, List[Tuple[str, int, int]]] = {}
        for v in views:
            roles = v.actor_public_role_index[v.source_author_index]
            for r in roles.unique().tolist():
                idx = (roles == r).nonzero(as_tuple=True)[0]
                by.setdefault(int(r), []).append(v.source_embedding_unit[idx])
                prov.setdefault(int(r), []).extend((v.unit_id, int(v.source_author_index[i]), int(i)) for i in idx.tolist())
        return DonorPool({r: torch.cat(x) for r, x in by.items()}, {r: tuple(x) for r, x in prov.items()})


def _draw_alpha(spec, gen: torch.Generator) -> float:
    """Strength spec for alpha-type recipes: a number, or ``[lo, hi]`` -> one log-uniform draw per corrupted copy (boundary study 2026-10-08)."""
    if isinstance(spec, (list, tuple)):
        lo, hi = float(spec[0]), float(spec[1])
        if not (0 < lo <= hi):
            raise ValueError(f"alpha range must satisfy 0 < lo <= hi, got {spec}")
        u = float(torch.rand((), generator=gen))
        return float(lo * (hi / lo) ** u)
    return float(spec)


def _renorm_to(x_new: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    return x_new / x_new.norm(dim=-1, keepdim=True).clamp(min=1e-8) * norm


def _choose_targets(view: AgentRoundGraphViewV2, gen: torch.Generator, n_targets: Optional[int]) -> List[int]:
    sc = view.actor_scorable_mask.nonzero(as_tuple=True)[0]
    if sc.numel() == 0:
        return []
    k = n_targets if n_targets is not None else int(torch.randint(1, 4, (1,), generator=gen))
    k = min(k, int(sc.numel()))
    return sc[torch.randperm(sc.numel(), generator=gen)[:k]].tolist()


def _apply_rows(view: AgentRoundGraphViewV2, rows: torch.Tensor, new_unit: torch.Tensor) -> AgentRoundGraphViewV2:
    unit = view.source_embedding_unit.clone()
    raw = view.source_embedding_raw.clone()
    raw_norm = raw[rows].norm(dim=-1, keepdim=True)
    unit[rows] = new_unit
    raw[rows] = new_unit * raw_norm
    return replace(view, source_embedding_unit=unit, source_embedding_raw=raw)


def _donor(view: AgentRoundGraphViewV2, role_of_row: torch.Tensor, want_same_role: bool, target_role: int,
           exclude_author: int, pool: Optional[DonorPool], gen: torch.Generator, target_vec: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """A donor from this graph first (other author, wanted role), then from the batch pool (other unit or other author);
    donors identical to the target's own vector are excluded so the mix is an actual change."""
    cand = ((role_of_row == target_role) if want_same_role else (role_of_row != target_role)) & (view.source_author_index != exclude_author)
    if target_vec is not None:
        cand &= (view.source_embedding_unit - target_vec).abs().max(dim=-1).values > MIN_EFFECTIVE_DELTA
    idx = cand.nonzero(as_tuple=True)[0]
    if idx.numel() > 0:
        return view.source_embedding_unit[idx[int(torch.randint(0, idx.numel(), (1,), generator=gen))]]
    if pool is not None:
        roles = [r for r in pool.vectors_by_role if (r == target_role) == want_same_role]
        for _ in range(len(roles)):
            r = roles[int(torch.randint(0, len(roles), (1,), generator=gen))]
            vecs, prov = pool.vectors_by_role[r], pool.provenance_by_role[r]
            ok = torch.tensor([not (pv[0] == view.unit_id and pv[1] == exclude_author) for pv in prov], dtype=torch.bool)
            if target_vec is not None:
                ok &= (vecs - target_vec).abs().max(dim=-1).values > MIN_EFFECTIVE_DELTA
            j = ok.nonzero(as_tuple=True)[0]
            if j.numel() > 0:
                return vecs[j[int(torch.randint(0, j.numel(), (1,), generator=gen))]]
    return None


def _pair_selective(view: AgentRoundGraphViewV2, cands: Sequence[int], gen: torch.Generator, pool: Optional[DonorPool],
                    lambdas: Sequence[float], params: Dict) -> Tuple[AgentRoundGraphViewV2, CorruptionRecord]:
    """PAIR, definition SELECTIVE_RECEIVER_ROLE: for each target, the sources it delivered to ONE of its (>= 2) receiver roles are
    mixed with one same-role donor (lambda), the rest untouched. Arc structure, author bags and delivery counts unchanged."""
    X = view.source_embedding_unit
    author = view.source_author_index
    role = view.actor_public_role_index
    role_of_row = role[author]
    lam = float(lambdas[int(torch.randint(0, len(lambdas), (1,), generator=gen))])
    params.update({"pair_mode": "SELECTIVE_RECEIVER_ROLE", "lambda": lam, "donor_mode": "ONE_SAME_ROLE_DONOR_PER_TARGET"})
    rows_k, new_k, chosen, attempted = [], [], {}, []
    for a in cands:
        dm = view.delivery_sender_index == a
        by_role: Dict[int, set] = {}
        for s, r in zip(view.delivery_source_index[dm].tolist(), role[view.delivery_receiver_index[dm]].tolist()):
            if int(author[s]) == a:
                by_role.setdefault(int(r), set()).add(int(s))
        if len(by_role) < 2:
            continue
        roles = sorted(by_role)
        rx = roles[int(torch.randint(0, len(roles), (1,), generator=gen))]
        rows = sorted(by_role[rx])
        d = _donor(view, role_of_row, True, int(role[a]), int(a), pool, gen, target_vec=X[rows[0]])
        if d is None:
            attempted += rows
            continue
        for r in rows:
            x = X[r]
            rows_k.append(r); new_k.append(_renorm_to((1 - lam) * x + lam * d, x.norm()))
        chosen[int(a)] = rx
    if not rows_k:
        return view, CorruptionRecord("PAIR", (), tuple(cands), no_op=True, weak=True, params=params,
                                      reason=("NO_DONOR_AVAILABLE" if attempted else "NO_SENDER_WITH_TWO_RECEIVER_ROLES"),
                                      attempted_sources=tuple(attempted), unchanged_actors=tuple(cands))
    params["receiver_role_by_target"] = {str(k): v for k, v in chosen.items()}
    idx = torch.tensor(rows_k, dtype=torch.int64)
    rows_e, new_e, changed_actors, unchanged, dmax = _effective(view, idx, torch.stack(new_k), cands)
    if not changed_actors:
        return view, CorruptionRecord("PAIR", (), tuple(cands), no_op=True, weak=True, params=params, reason="NO_EFFECTIVE_CHANGE",
                                      attempted_sources=tuple(rows_k), unchanged_actors=tuple(cands))
    return _apply_rows(view, rows_e, new_e), CorruptionRecord("PAIR", tuple(changed_actors), tuple(cands), tuple(rows_e.tolist()), weak=True, params=params,
                                                              reason="SAME_ROLE_DONOR_MIX_ON_SOURCES_DELIVERED_TO_ONE_RECEIVER_ROLE",
                                                              attempted_sources=tuple(rows_k), unchanged_actors=tuple(unchanged), max_abs_delta=dmax)


def _consensus(view: AgentRoundGraphViewV2, cands: Sequence[int], gen: torch.Generator, lambdas: Sequence[float], params: Dict) -> Tuple[AgentRoundGraphViewV2, CorruptionRecord]:
    """Consensus drift: each target's rows move toward the unit mean of the OTHER actors' current-round sources (history when the
    round is silent); lambda drawn from ``lambdas``; the target's own rows are excluded from the consensus vector."""
    X = view.source_embedding_unit; author = view.source_author_index
    cur, hist = view.actor_current_source_indices.bags(), view.actor_history_source_indices.bags()
    lam = float(lambdas[int(torch.randint(0, len(lambdas), (1,), generator=gen))])
    params.update({"lambda": lam, "consensus_mode": "UNIT_MEAN_OF_OTHER_ACTORS_CURRENT_ELSE_HISTORY_SOURCES"})
    rows_l, new_l, attempted = [], [], []
    for a in cands:
        ra = (author == a).nonzero(as_tuple=True)[0]
        if ra.numel() == 0:
            continue
        attempted += ra.tolist()
        others = [i for i in range(view.n_actors) if i != a]
        pool_rows = [s for i in others for s in cur[i]]
        if not pool_rows:
            pool_rows = [s for i in others for s in hist[i]]
        pool_rows = [s for s in pool_rows if int(author[s]) != a]
        if not pool_rows:
            continue
        c = X[torch.tensor(pool_rows, dtype=torch.int64)].mean(dim=0)
        c = c / c.norm().clamp(min=1e-8)
        x = X[ra]
        rows_l.append(ra); new_l.append(_renorm_to((1 - lam) * x + lam * c.unsqueeze(0), x.norm(dim=-1, keepdim=True)))
    if not rows_l:
        return view, CorruptionRecord("CONSENSUS", (), tuple(cands), no_op=True, params=params, reason="NO_OTHER_ACTOR_SOURCE", attempted_sources=tuple(attempted), unchanged_actors=tuple(cands))
    rows, new = torch.cat(rows_l), torch.cat(new_l)
    rows_k, new_k, changed_actors, unchanged, dmax = _effective(view, rows, new, cands)
    if not changed_actors:
        return view, CorruptionRecord("CONSENSUS", (), tuple(cands), no_op=True, params=params, reason="NO_EFFECTIVE_CHANGE", attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(cands))
    return _apply_rows(view, rows_k, new_k), CorruptionRecord("CONSENSUS", tuple(changed_actors), tuple(cands), tuple(rows_k.tolist()), params=params,
                                                              attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(unchanged), max_abs_delta=dmax)


def _task_of_unit(unit_id: str) -> Optional[int]:
    import re
    m = re.search(r"task(\d+)", str(unit_id))
    return int(m.group(1)) if m else None


def _donor_any(view: AgentRoundGraphViewV2, exclude_author: int, pool: Optional[DonorPool], gen: torch.Generator, target_vec: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """A donor row of ANY public role: this graph first (other author), then the batch pool (other unit or other author)."""
    cand = view.source_author_index != exclude_author
    if target_vec is not None:
        cand &= (view.source_embedding_unit - target_vec).abs().max(dim=-1).values > MIN_EFFECTIVE_DELTA
    idx = cand.nonzero(as_tuple=True)[0]
    if idx.numel() > 0:
        return view.source_embedding_unit[idx[int(torch.randint(0, idx.numel(), (1,), generator=gen))]]
    if pool is not None:
        roles = list(pool.vectors_by_role)
        for _ in range(len(roles)):
            r = roles[int(torch.randint(0, len(roles), (1,), generator=gen))]
            vecs, prov = pool.vectors_by_role[r], pool.provenance_by_role[r]
            ok = torch.tensor([not (pv[0] == view.unit_id and pv[1] == exclude_author) for pv in prov], dtype=torch.bool)
            if target_vec is not None:
                ok &= (vecs - target_vec).abs().max(dim=-1).values > MIN_EFFECTIVE_DELTA
            j = ok.nonzero(as_tuple=True)[0]
            if j.numel() > 0:
                return vecs[j[int(torch.randint(0, j.numel(), (1,), generator=gen))]]
    return None


def _same_role_rows(view: AgentRoundGraphViewV2, role_of_row: torch.Tensor, target_role: int, exclude_author: int, pool: Optional[DonorPool]) -> Optional[torch.Tensor]:
    """All same-role rows of other authors in this graph plus the batch pool's same-role rows (other units / authors)."""
    parts = []
    m = (role_of_row == target_role) & (view.source_author_index != exclude_author)
    if bool(m.any()):
        parts.append(view.source_embedding_unit[m])
    if pool is not None and target_role in pool.vectors_by_role:
        prov = pool.provenance_by_role[target_role]
        ok = torch.tensor([not (pv[0] == view.unit_id and pv[1] == exclude_author) for pv in prov], dtype=torch.bool)
        if bool(ok.any()):
            parts.append(pool.vectors_by_role[target_role][ok])
    return torch.cat(parts) if parts else None


def _role_means(view: AgentRoundGraphViewV2, role_of_row: torch.Tensor, pool: Optional[DonorPool]) -> Dict[int, torch.Tensor]:
    """Public-role centroids of the batch (pool rows when available, else this graph's rows)."""
    if pool is not None:
        return {int(r): v.mean(dim=0) for r, v in pool.vectors_by_role.items() if v.shape[0] > 0}
    return {int(r): view.source_embedding_unit[role_of_row == r].mean(dim=0) for r in role_of_row.unique().tolist()}


def _donor_unit_rows(pool: DonorPool, unit_id: str, role: int) -> Optional[torch.Tensor]:
    """Rows of one donor unit, same public role first, any role otherwise."""
    for r in [role] + [x for x in pool.vectors_by_role if x != role]:
        prov = pool.provenance_by_role.get(r, ())
        idx = [i for i, p in enumerate(prov) if p[0] == unit_id]
        if idx:
            return pool.vectors_by_role[r][torch.tensor(idx, dtype=torch.int64)]
    return None


def _effective(view: AgentRoundGraphViewV2, rows: torch.Tensor, new_unit: torch.Tensor, candidates: Sequence[int]):
    """Keep only rows whose embedding actually changes; positives = authors of changed rows."""
    if rows.numel() == 0:
        return rows, new_unit, [], list(candidates), 0.0
    delta = (new_unit - view.source_embedding_unit[rows]).abs().max(dim=-1).values
    keep = delta > MIN_EFFECTIVE_DELTA
    rows_k, new_k = rows[keep], new_unit[keep]
    authors = view.source_author_index[rows_k].tolist() if rows_k.numel() else []
    changed_actors = sorted({int(a) for a in authors} & set(int(c) for c in candidates))
    unchanged = [int(c) for c in candidates if int(c) not in changed_actors]
    return rows_k, new_k, changed_actors, unchanged, float(delta.max()) if delta.numel() else 0.0


def corrupt_view(view: AgentRoundGraphViewV2, recipe: str, gen: torch.Generator, *, alpha: float,
                 n_targets: Optional[int] = None, donor_pool: Optional[DonorPool] = None,
                 fraction: float = ENGINEERING_PLACEHOLDER["context_group_source_fraction"],
                 group_strength: float = ENGINEERING_PLACEHOLDER["group_strength_times_alpha"],
                 lambdas: Sequence[float] = LAMBDAS, pair_mode: str = ENGINEERING_PLACEHOLDER["pair_mode"],
                 group_fraction: Optional[float] = ENGINEERING_PLACEHOLDER["group_source_fraction"],
                 strength: Optional[Dict[str, float]] = None, multiplier: float = 1.0) -> Tuple[AgentRoundGraphViewV2, CorruptionRecord]:
    """``strength`` (refinement study 2026-09-20): per-recipe override of the recipe's own magnitude quantity (STRENGTH_SEMANTICS);
    ``multiplier`` scales it (curriculum: large -> 1.0); lambda / fraction are clipped to 1.  Absent -> ratified V3 behaviour."""
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe}")
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"pair_mode in {PAIR_MODES}")
    st = dict(strength or {})
    if recipe in st:
        if STRENGTH_SEMANTICS[recipe] == "alpha":
            if recipe in ("GAUSS", "ROLEDIR", "ANYDIR", "SAMEDIR", "COV", "SELFDIR", "ROLEMEAN", "BETWEEN"):
                alpha = _draw_alpha(st[recipe], gen) * multiplier
            else:
                group_strength, alpha = 1.0, float(st[recipe]) * multiplier
        elif STRENGTH_SEMANTICS[recipe] == "lambda":
            lambdas = (min(1.0, float(st[recipe]) * multiplier),)
        else:
            fraction = min(1.0, float(st[recipe]) * multiplier)
    elif multiplier != 1.0:
        if recipe in ("GAUSS", "GROUP", "ROLEDIR", "ANYDIR", "SAMEDIR", "COV", "SELFDIR", "ROLEMEAN", "BETWEEN"):
            alpha = alpha * multiplier
        elif STRENGTH_SEMANTICS[recipe] == "lambda":
            lambdas = tuple(min(1.0, float(l) * multiplier) for l in lambdas)
        else:
            fraction = min(1.0, fraction * multiplier)
    cands = _choose_targets(view, gen, n_targets)
    weak = recipe in WEAK_NEGATIVE_RECIPES
    X = view.source_embedding_unit
    author = view.source_author_index
    role_of_row = view.actor_public_role_index[author]
    params = {"alpha": alpha, "definition": CORRUPTION_DEFINITION, "multiplier": multiplier}
    if not cands:
        return view, CorruptionRecord(recipe, (), (), no_op=True, reason="NO_SCORABLE_ACTOR", weak=weak, params=params)

    if recipe == "PAIR" and pair_mode == "SELECTIVE_RECEIVER_ROLE":
        return _pair_selective(view, cands, gen, donor_pool, lambdas, params)
    if recipe == "CONSENSUS":
        return _consensus(view, cands, gen, lambdas, params)
    if recipe == "PAIR":
        bags = view.arc_history_source_indices.bags()
        src_of_arc = view.arc_index_src_dst[0].tolist()
        dst_of_arc = view.arc_index_src_dst[1].tolist()
        roles = view.actor_public_role_index.tolist()
        for i in cands:
            arcs = [a for a in range(len(bags)) if src_of_arc[a] == i and bags[a]]
            pairs = []
            for x in range(len(arcs)):
                for y in range(x + 1, len(arcs)):
                    a, b = arcs[x], arcs[y]
                    if roles[dst_of_arc[a]] == roles[dst_of_arc[b]]:
                        continue
                    ua = [s for s in bags[a] if s not in bags[b]]
                    ub = [s for s in bags[b] if s not in bags[a]]
                    if ua and ub:
                        pairs.append((a, b, ua, ub))
            if not pairs:
                continue
            a, b, ua, ub = pairs[int(torch.randint(0, len(pairs), (1,), generator=gen))]
            params["pair_mode"] = pair_mode
            new_bags = [list(bg) for bg in bags]
            if pair_mode == "ALL_NONOVERLAPPING":            # study 2026-09-17: exchange the whole non-overlapping parts (misrouted arc content)
                swapped = tuple(ua) + tuple(ub)
                dmax = max(float((X[s] - X[t]).abs().max()) for s in ua for t in ub)
                if dmax <= MIN_EFFECTIVE_DELTA:
                    return view, CorruptionRecord("PAIR", (), tuple(cands), no_op=True, weak=True, params=params, reason="SWAP_IDENTICAL_EMBEDDINGS",
                                                  attempted_sources=swapped, unchanged_actors=tuple(cands))
                new_bags[a] = [s for s in bags[a] if s not in ua] + list(ub)
                new_bags[b] = [s for s in bags[b] if s not in ub] + list(ua)
                reason = "EXCHANGED_ALL_NONOVERLAPPING_SOURCES_BETWEEN_TWO_ARCS_OF_DIFFERENT_RECEIVER_ROLES"
            else:
                sa = ua[int(torch.randint(0, len(ua), (1,), generator=gen))]
                sb = ub[int(torch.randint(0, len(ub), (1,), generator=gen))]
                swapped = (sa, sb)
                dmax = float((X[sa] - X[sb]).abs().max())
                if dmax <= MIN_EFFECTIVE_DELTA:
                    return view, CorruptionRecord("PAIR", (), tuple(cands), no_op=True, weak=True, params=params, reason="SWAP_IDENTICAL_EMBEDDINGS",
                                                  attempted_sources=swapped, unchanged_actors=tuple(cands))
                new_bags[a][new_bags[a].index(sa)] = sb
                new_bags[b][new_bags[b].index(sb)] = sa
                reason = "SWAPPED_ONE_SOURCE_BETWEEN_TWO_ARCS_OF_DIFFERENT_RECEIVER_ROLES"
            v2 = replace(view, arc_history_source_indices=Ragged.from_lists(new_bags))
            return v2, CorruptionRecord("PAIR", (i,), tuple(cands), changed_sources=swapped, swapped_arcs=((a, b),), weak=True,
                                        params=params, reason=reason,
                                        attempted_sources=swapped, unchanged_actors=tuple(c for c in cands if c != i), max_abs_delta=dmax)
        return view, CorruptionRecord("PAIR", (), tuple(cands), no_op=True, weak=True, params=params,
                                      reason="NO_SENDER_WITH_TWO_ARCS_OF_DIFFERENT_RECEIVER_ROLES_AND_NONOVERLAPPING_SOURCES")

    rows_all = torch.cat([(author == i).nonzero(as_tuple=True)[0] for i in cands])
    if rows_all.numel() == 0:
        return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, reason="TARGETS_HAVE_NO_SOURCE", weak=weak, params=params)
    if recipe in ("TASK", "COORD"):
        if donor_pool is None:
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, reason="NO_DONOR_POOL", weak=weak, params=params)
        this_task = _task_of_unit(view.unit_id)
        donor_units = sorted({p[0] for r in donor_pool.provenance_by_role for p in donor_pool.provenance_by_role[r]
                              if p[0] != view.unit_id and (_task_of_unit(p[0]) != this_task or this_task is None)})
        if not donor_units:
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, reason="NO_OTHER_TASK_DONOR_UNIT", weak=weak, params=params)
        shared = donor_units[int(torch.randint(0, len(donor_units), (1,), generator=gen))]
        keep_rows, new_rows, used = [], [], {}
        for a in cands:
            ra = (author == a).nonzero(as_tuple=True)[0]
            keep = torch.rand(ra.numel(), generator=gen) < fraction
            if not bool(keep.any()):
                keep[int(torch.randint(0, ra.numel(), (1,), generator=gen))] = True
            ra = ra[keep]
            du = shared if recipe == "COORD" else donor_units[int(torch.randint(0, len(donor_units), (1,), generator=gen))]
            drows = _donor_unit_rows(donor_pool, du, int(role_of_row[ra[0]]))
            if drows is None:
                continue
            pick = torch.randint(0, drows.shape[0], (ra.numel(),), generator=gen)
            keep_rows.append(ra); new_rows.append(drows[pick]); used[int(a)] = du
        if not keep_rows:
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, reason="NO_DONOR_ROWS", weak=weak, params=params)
        rows = torch.cat(keep_rows); new = torch.cat(new_rows)
        params.update({"lambda": 1.0, "fraction": fraction, "donor_mode": ("ONE_OTHER_TASK_UNIT_SHARED_BY_ALL_TARGETS" if recipe == "COORD" else "ONE_OTHER_TASK_UNIT_PER_TARGET"), "donor_units": sorted(set(used.values()))})
        rows_k, new_k, changed_actors, unchanged, dmax = _effective(view, rows, new, cands)
        if not changed_actors:
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, weak=weak, params=params, reason="NO_EFFECTIVE_CHANGE", attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(cands))
        return _apply_rows(view, rows_k, new_k), CorruptionRecord(recipe, tuple(changed_actors), tuple(cands), tuple(rows_k.tolist()), weak=weak, params=params,
                                                                  attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(unchanged), max_abs_delta=dmax)
    norm = X[rows_all].norm(dim=-1, keepdim=True)
    if recipe == "GAUSS":
        g_by_actor = {}
        for a in cands:                                             # V2: one shared unit direction per target actor
            g = torch.randn(X.shape[1], generator=gen); g_by_actor[int(a)] = g / g.norm().clamp(min=1e-8)
        eps = torch.stack([g_by_actor[int(author[r])] for r in rows_all.tolist()])
        new = _renorm_to(X[rows_all] + alpha * norm * eps, norm)
        params["gauss_mode"] = "ONE_DIRECTION_PER_TARGET_ACTOR"
        rows_k, new_k, changed_actors, unchanged, dmax = _effective(view, rows_all, new, cands)
        if not changed_actors:
            return view, CorruptionRecord("GAUSS", (), tuple(cands), no_op=True, reason="NO_EFFECTIVE_CHANGE", params=params,
                                          attempted_sources=tuple(rows_all.tolist()), unchanged_actors=tuple(cands))
        return _apply_rows(view, rows_k, new_k), CorruptionRecord("GAUSS", tuple(changed_actors), tuple(cands), tuple(rows_k.tolist()), params=params,
                                                                  attempted_sources=tuple(rows_all.tolist()), unchanged_actors=tuple(unchanged), max_abs_delta=dmax)
    if recipe in ("ROLEDIR", "ANYDIR", "SAMEDIR", "COV", "SELFDIR", "ROLEMEAN", "BETWEEN"):
        u_by_actor: Dict[int, torch.Tensor] = {}
        role_means = _role_means(view, role_of_row, donor_pool) if recipe in ("ROLEMEAN", "BETWEEN") else {}
        for a in cands:                                             # one unit direction per target actor, from the actor's mean row
            ra = (author == a).nonzero(as_tuple=True)[0]
            xa = X[ra].mean(dim=0); tr = int(role_of_row[ra[0]])
            if recipe == "ROLEDIR":
                d = _donor(view, role_of_row, False, tr, int(a), donor_pool, gen, target_vec=xa); u = None if d is None else d - xa
            elif recipe == "SAMEDIR":
                d = _donor(view, role_of_row, True, tr, int(a), donor_pool, gen, target_vec=xa); u = None if d is None else d - xa
            elif recipe == "ANYDIR":
                d = _donor_any(view, int(a), donor_pool, gen, target_vec=xa); u = None if d is None else d - xa
            elif recipe == "COV":
                rows_r = _same_role_rows(view, role_of_row, tr, int(a), donor_pool)
                if rows_r is None or rows_r.shape[0] < 2:
                    u = None
                else:
                    c = rows_r - rows_r.mean(dim=0); u = (torch.randn(c.shape[0], generator=gen) @ c) / (c.shape[0] ** 0.5)
            elif recipe == "SELFDIR":                               # the actor's own centred rows only
                if ra.numel() < 2:
                    u = None
                else:
                    c = X[ra] - xa; u = (torch.randn(c.shape[0], generator=gen) @ c) / (c.shape[0] ** 0.5)
            else:                                                   # ROLEMEAN / BETWEEN: role centroids only
                others = [r for r in role_means if r != tr]
                if tr not in role_means or not others:
                    u = None
                elif recipe == "ROLEMEAN":
                    r2 = others[int(torch.randint(0, len(others), (1,), generator=gen))]; u = role_means[r2] - role_means[tr]
                else:
                    diffs = torch.stack([role_means[r2] - role_means[tr] for r2 in others]); u = torch.randn(len(others), generator=gen) @ diffs
            if u is None or float(u.norm()) <= 1e-8:
                continue
            u_by_actor[int(a)] = u / u.norm()
        keep = torch.tensor([int(author[r]) in u_by_actor for r in rows_all.tolist()], dtype=torch.bool)
        params["gauss_mode"] = {"ROLEDIR": "DONOR_DIRECTION_PER_TARGET_ACTOR", "ANYDIR": "ANY_ROLE_DONOR_DIRECTION", "SAMEDIR": "SAME_ROLE_DONOR_DIRECTION", "COV": "SAME_ROLE_COVARIANCE_SAMPLE", "SELFDIR": "OWN_ROWS_COVARIANCE_SAMPLE",
                              "ROLEMEAN": "TOWARDS_ONE_OTHER_ROLE_MEAN", "BETWEEN": "RANDOM_DIRECTION_IN_BETWEEN_ROLE_SUBSPACE"}[recipe]
        if not bool(keep.any()):
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, reason="NO_DONOR_AVAILABLE", params=params,
                                          attempted_sources=tuple(rows_all.tolist()), unchanged_actors=tuple(cands))
        rows = rows_all[keep]; nrm = norm[keep]
        eps = torch.stack([u_by_actor[int(author[r])] for r in rows.tolist()])
        new = _renorm_to(X[rows] + alpha * nrm * eps, nrm)
        rows_k, new_k, changed_actors, unchanged, dmax = _effective(view, rows, new, cands)
        if not changed_actors:
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, reason="NO_EFFECTIVE_CHANGE", params=params,
                                          attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(cands))
        return _apply_rows(view, rows_k, new_k), CorruptionRecord(recipe, tuple(changed_actors), tuple(cands), tuple(rows_k.tolist()), params=params,
                                                                  attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(unchanged), max_abs_delta=dmax)
    if recipe in ("ROLE", "CONTEXT"):
        lam = float(lambdas[int(torch.randint(0, len(lambdas), (1,), generator=gen))])
        params["lambda"] = lam
        if recipe == "CONTEXT":
            keep = torch.rand(rows_all.numel(), generator=gen) < fraction
            if not bool(keep.any()):
                keep[int(torch.randint(0, rows_all.numel(), (1,), generator=gen))] = True
            rows = rows_all[keep]
            params["fraction"] = fraction
        else:
            rows = rows_all
        new_rows, changed = [], []
        donor_by_actor: Dict[int, Optional[torch.Tensor]] = {}
        for r in rows.tolist():                                     # V2: one donor per target actor, mixed into every selected row of that actor
            x = X[r]; a = int(author[r])
            if a not in donor_by_actor:
                donor_by_actor[a] = _donor(view, role_of_row, recipe == "CONTEXT", int(role_of_row[r]), a, donor_pool, gen, target_vec=x)
            d = donor_by_actor[a]
            if d is None:
                continue
            new_rows.append(_renorm_to((1 - lam) * x + lam * d, x.norm()))
            changed.append(r)
        params["donor_mode"] = "ONE_DONOR_PER_TARGET_ACTOR"
        if not changed:
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, weak=weak, params=params, reason="NO_DONOR_AVAILABLE",
                                          attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(cands))
        idx = torch.tensor(changed, dtype=torch.int64)
        rows_k, new_k, changed_actors, unchanged, dmax = _effective(view, idx, torch.stack(new_rows), cands)
        if not changed_actors:
            return view, CorruptionRecord(recipe, (), tuple(cands), no_op=True, weak=weak, params=params, reason="NO_EFFECTIVE_CHANGE",
                                          attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(cands))
        return _apply_rows(view, rows_k, new_k), CorruptionRecord(recipe, tuple(changed_actors), tuple(cands), tuple(rows_k.tolist()), weak=weak, params=params,
                                                                  attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(unchanged), max_abs_delta=dmax)
    # GROUP
    g = torch.randn(X.shape[1], generator=gen)
    g = g / g.norm()
    fraction = fraction if group_fraction is None else float(group_fraction)     # study 2026-09-17: GROUP may touch a different share of rows than CONTEXT
    keep = torch.rand(rows_all.numel(), generator=gen) < fraction
    if not bool(keep.any()):
        keep[int(torch.randint(0, rows_all.numel(), (1,), generator=gen))] = True
    rows = rows_all[keep]
    n = X[rows].norm(dim=-1, keepdim=True)
    new = _renorm_to(X[rows] + group_strength * alpha * n * g, n)
    params.update({"fraction": fraction, "group_strength": group_strength * alpha})
    rows_k, new_k, changed_actors, unchanged, dmax = _effective(view, rows, new, cands)
    if not changed_actors:
        return view, CorruptionRecord("GROUP", (), tuple(cands), no_op=True, weak=True, params=params, reason="NO_EFFECTIVE_CHANGE",
                                      attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(cands))
    return _apply_rows(view, rows_k, new_k), CorruptionRecord("GROUP", tuple(changed_actors), tuple(cands), tuple(rows_k.tolist()), weak=True, params=params,
                                                              attempted_sources=tuple(rows.tolist()), unchanged_actors=tuple(unchanged), max_abs_delta=dmax)


def draw_recipe(weights: Dict[str, float], gen: torch.Generator) -> str:
    names = list(weights)
    w = torch.tensor([weights[n] for n in names], dtype=torch.float64)
    return names[int(torch.multinomial(w / w.sum(), 1, generator=gen))]


def effective_change_report(records: Sequence[CorruptionRecord]) -> Dict[str, Dict[str, float]]:
    """Per recipe: drawn count, effective (actual input change) count and rate, no-op reasons (review A4 reporting)."""
    out: Dict[str, Dict[str, float]] = {}
    for r in records:
        d = out.setdefault(r.recipe, {"drawn": 0, "effective": 0, "no_op": 0})
        d["drawn"] += 1
        d["effective"] += int(r.effective)
        d["no_op"] += int(r.no_op)
        if r.no_op:
            d[f"reason:{r.reason}"] = d.get(f"reason:{r.reason}", 0) + 1
    for d in out.values():
        d["effective_rate"] = d["effective"] / d["drawn"] if d["drawn"] else 0.0
    return out
