"""Method adapters V2 over ``AgentRoundGraphViewV2`` (P5/7 §3; adapter revision §9-§11).

Information budgets are enforced structurally, not by convention:
* G-Safeguard and BlindGuard adapters operate on a role-redacted view; any
  read of ``actor_public_role_index`` raises ``InformationBudgetError``.
* MH-Guard reads the public-role index (R0 exports the same schema but the R0
  graph branch must not consume the role tensors; that is a model obligation).
* No adapter accepts, reads or emits truth, condition, utility or sidecar data.
  ``GSHistoryBatchV2.y_fit_only`` exists only so a typed D_fit trainer can
  populate it after a protected TruthChannel join; it is ``None`` here.

Projections follow the encoder contract: G and Blind consume ``raw``; MH
consumes ``unit``. Adapters never pre-average across actors or recipients:
G receives authored history bags plus exact directed-arc history bags and a
separate masked-mean *bridge* produces its fixed-size graph input; Blind
groups fragments into AuthoredTurns only by explicit same-generation evidence
and takes the equal-weight mean of turns; MH receives source bags as-is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import torch

from .loaders import masked_mean, pad_bags
from .view_builder import AgentRoundGraphViewV2

RELATION_MODES: Tuple[str, ...] = ("R0", "R1")
GS_MODE_PAPER = "GS-PAPER-MARBLE-V2"
GS_BRIDGE_MASKED_MEAN = "masked_mean"
BG_MODE_PRIMARY = "BG-AUTHORED-TURN-MEAN-V2"
BG_TIMING = "EARLIEST_COMPLETE_INITIAL_GENERATION_SCORE_ONCE_CARRY_FORWARD"
BG_COMPLETION_RECORD = "ROUND_CLOSED_BY_POLICY_WITH_ALL_ROUND_END_REPORTS_AND_EVERY_ACTOR_CURRENT_SOURCE"  # option A (strict), user 2026-09-12
BG_MODE_PER_CHECKPOINT = "BG-AUTHORED-TURN-MEAN-PER-CHECKPOINT-CARRY-V2"        # comparator row policy, user 2026-09-13
BG_TIMING_PER_CHECKPOINT = "EVERY_CHECKPOINT_CURRENT_ROUND_TURN_MEAN_CARRY_FORWARD_LATEST_EARLIER_ROUND_WHEN_SILENT"
BG_COMPLETION_PER_CHECKPOINT = "NOT_REQUIRED_SCORED_AT_EVERY_CHECKPOINT_LIKE_MH"
MH_ADAPTER_ID = "MHGuardAdapterV2"


class InformationBudgetError(PermissionError):
    """A method read a field outside its declared information budget."""


class RoleRedactedView:
    """Proxy that forwards every field except the public-role index."""
    __slots__ = ("_view",)
    _REDACTED = ("actor_public_role_index",)

    def __init__(self, view: AgentRoundGraphViewV2):
        object.__setattr__(self, "_view", view)

    def __getattr__(self, name: str):
        if name in RoleRedactedView._REDACTED:
            raise InformationBudgetError(f"{name} is not available to this method")
        return getattr(object.__getattribute__(self, "_view"), name)

    def __setattr__(self, name, value):
        raise AttributeError("views are immutable")


def redact_public_role(view: Union[AgentRoundGraphViewV2, RoleRedactedView]) -> RoleRedactedView:
    return view if isinstance(view, RoleRedactedView) else RoleRedactedView(view)


# ============================================================================ G-Safeguard
@dataclass(frozen=True)
class GSHistoryBatchV2:
    mode_id: str
    view_id: str
    actor_ids: Tuple[str, ...]
    projection: str
    node_history_values: torch.Tensor        # [N, Ln, D]
    node_history_mask: torch.Tensor          # [N, Ln]
    node_history_source_index: torch.Tensor  # [N, Ln], -1 pad
    edge_index_src_dst: torch.Tensor         # [2, E]
    edge_history_values: torch.Tensor        # [E, Le, D]
    edge_history_mask: torch.Tensor          # [E, Le]
    edge_history_source_index: torch.Tensor  # [E, Le], -1 pad
    node_mask: torch.Tensor                  # [N]
    y_fit_only: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class GSGraphInput:
    view_id: str
    bridge_id: str
    x_node: torch.Tensor        # [N, D]
    edge_index: torch.Tensor    # [2, E]
    edge_attr: torch.Tensor     # [E, D]
    node_mask: torch.Tensor     # [N]
    y: Optional[torch.Tensor] = None


def adapt_gs_paper_marble_v2(view: Union[AgentRoundGraphViewV2, RoleRedactedView]) -> GSHistoryBatchV2:
    v = redact_public_role(view)
    X = v.source_embedding_raw
    nh, nm, ni = pad_bags(X, v.actor_history_source_indices.bags())
    arc_bags = v.arc_history_source_indices.bags()
    if any(len(b) == 0 for b in arc_bags):
        raise ValueError("an arc without delivered sources must not be an edge")
    eh, em, ei = pad_bags(X, arc_bags)
    return GSHistoryBatchV2(GS_MODE_PAPER, v.view_id, tuple(v.actor_ids), "raw", nh, nm, ni,
                            v.arc_index_src_dst.clone(), eh, em, ei, v.actor_scorable_mask.clone(), None)


def gs_bridge_masked_mean(b: GSHistoryBatchV2) -> GSGraphInput:
    if b.y_fit_only is not None and b.y_fit_only.shape[0] != b.node_mask.shape[0]:
        raise ValueError("y_fit_only misaligned with nodes")
    if bool((~b.edge_history_mask.any(dim=1)).any()):
        raise ValueError("edge with empty history")
    x = masked_mean(b.node_history_values, b.node_history_mask)
    ea = masked_mean(b.edge_history_values, b.edge_history_mask)
    return GSGraphInput(b.view_id, GS_BRIDGE_MASKED_MEAN, x, b.edge_index_src_dst.clone(), ea, b.node_mask.clone(),
                        None if b.y_fit_only is None else b.y_fit_only.clone())


# ============================================================================ BlindGuard
@dataclass(frozen=True)
class BlindGuardGraphInput:
    mode_id: str
    timing_policy: str
    view_id: str
    unit_id: str
    actor_ids: Tuple[str, ...]
    projection: str
    selected_checkpoint_index: int
    x_actor: torch.Tensor            # [N, D]
    adjacency_src_dst: torch.Tensor  # [N, N] float32, 1.0 on realized source->destination arcs
    actor_mask: torch.Tensor         # [N]
    n_turns_per_actor: Tuple[int, ...]
    n_fragments_per_actor: Tuple[int, ...]
    turn_source_indices: Tuple[Tuple[Tuple[int, ...], ...], ...]   # per actor, per turn
    completion_record: str = BG_COMPLETION_RECORD
    carried_forward: Tuple[bool, ...] = ()   # per-checkpoint mode: silent actor, latest earlier round used


@dataclass(frozen=True)
class BlindGuardUnavailable:
    mode_id: str
    timing_policy: str
    unit_id: str
    actor_ids: Tuple[str, ...]
    status: str
    reason: str
    actor_mask: torch.Tensor         # all False
    candidate_checkpoints: Tuple[int, ...]


def _authored_turns(bag: Sequence[int], generation_id: Sequence[Optional[str]]) -> List[List[int]]:
    """Group current sources into AuthoredTurns by explicit generation evidence only."""
    groups: dict = {}
    order: List[tuple] = []
    for i in bag:
        g = generation_id[i]
        key = ("generation", g) if g is not None else ("single", int(i))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(int(i))
    return [groups[k] for k in order]


def adapt_bg_authored_turn_mean_v2(views: Sequence[Union[AgentRoundGraphViewV2, RoleRedactedView]]
                                   ) -> Union[BlindGuardGraphInput, BlindGuardUnavailable]:
    vs = sorted((redact_public_role(v) for v in views), key=lambda v: v.checkpoint_index)
    if not vs:
        raise ValueError("no views")
    unit_id = vs[0].unit_id
    if any(v.unit_id != unit_id for v in vs):
        raise ValueError("views from different episodes")
    chosen = None
    for v in vs:
        cur = v.actor_current_source_indices.bags()
        round_complete = bool(v.checkpoint_round_closed) and int(v.checkpoint_round_end_reports) >= v.n_actors
        if round_complete and all(len(b) > 0 for b in cur):
            chosen = v
            break
    if chosen is None:
        return BlindGuardUnavailable(BG_MODE_PRIMARY, BG_TIMING, unit_id, tuple(vs[0].actor_ids), "TYPED_UNAVAILABLE",
                                     "NO_CLOSED_ROUND_WITH_ALL_REPORTS_AND_EVERY_ROSTER_ACTOR_CURRENT_SOURCE",
                                     torch.zeros(len(vs[0].actor_ids), dtype=torch.bool),
                                     tuple(v.checkpoint_index for v in vs))
    v = chosen
    X = v.source_embedding_raw
    N = v.n_actors
    rows, n_turns, n_frag, turn_idx = [], [], [], []
    for bag in v.actor_current_source_indices.bags():
        turns = _authored_turns(bag, v.source_generation_id)
        te = torch.stack([X.index_select(0, torch.tensor(t, dtype=torch.int64)).mean(dim=0) for t in turns])
        rows.append(te.mean(dim=0))
        n_turns.append(len(turns))
        n_frag.append(len(bag))
        turn_idx.append(tuple(tuple(t) for t in turns))
    adj = torch.zeros((N, N), dtype=torch.float32)
    ai = v.arc_index_src_dst
    adj[ai[0], ai[1]] = 1.0
    if bool(adj.diagonal().any()):
        raise ValueError("self loop in realized arcs")
    return BlindGuardGraphInput(BG_MODE_PRIMARY, BG_TIMING, v.view_id, unit_id, tuple(v.actor_ids), "raw",
                                v.checkpoint_index, torch.stack(rows), adj, v.actor_scorable_mask.clone(),
                                tuple(n_turns), tuple(n_frag), tuple(turn_idx))


def adapt_bg_per_checkpoint_v2(view: Union[AgentRoundGraphViewV2, RoleRedactedView]) -> BlindGuardGraphInput:
    """BlindGuard comparator input at ONE checkpoint (user decision 2026-09-13: Blind is scored at every checkpoint so
    that its rows pair with MH-Guard's). x_actor = mean over the actor's AuthoredTurns of the current round; an actor
    silent in this round carries the turn mean of its latest earlier round; an actor with no authored source through
    the cutoff has a zero row and is not scorable. No round-completion requirement. Roles are redacted as before."""
    v = redact_public_role(view)
    X = v.source_embedding_raw
    N = v.n_actors
    cur_bags = v.actor_current_source_indices.bags()
    hist_bags = v.actor_history_source_indices.bags()
    rows, n_turns, n_frag, turn_idx, present, carried = [], [], [], [], [], []
    for i in range(N):
        bag, carry = list(cur_bags[i]), False
        if not bag and hist_bags[i]:
            cps = [int(v.source_checkpoint_index[j]) for j in hist_bags[i]]
            last = max(cps)
            bag, carry = [int(j) for j, c in zip(hist_bags[i], cps) if c == last], True
        if not bag:
            rows.append(torch.zeros(X.shape[1], dtype=X.dtype)); n_turns.append(0); n_frag.append(0); turn_idx.append(()); present.append(False); carried.append(False)
            continue
        turns = _authored_turns(bag, v.source_generation_id)
        te = torch.stack([X.index_select(0, torch.tensor(t, dtype=torch.int64)).mean(dim=0) for t in turns])
        rows.append(te.mean(dim=0)); n_turns.append(len(turns)); n_frag.append(len(bag)); turn_idx.append(tuple(tuple(t) for t in turns))
        present.append(True); carried.append(carry)
    adj = torch.zeros((N, N), dtype=torch.float32)
    ai = v.arc_index_src_dst
    adj[ai[0], ai[1]] = 1.0
    if bool(adj.diagonal().any()):
        raise ValueError("self loop in realized arcs")
    mask = torch.tensor(present, dtype=torch.bool) & v.actor_scorable_mask
    out = BlindGuardGraphInput(BG_MODE_PER_CHECKPOINT, BG_TIMING_PER_CHECKPOINT, v.view_id, v.unit_id, tuple(v.actor_ids), "raw",
                               v.checkpoint_index, torch.stack(rows), adj, mask, tuple(n_turns), tuple(n_frag), tuple(turn_idx),
                               completion_record=BG_COMPLETION_PER_CHECKPOINT, carried_forward=tuple(carried))
    return out


# ============================================================================ MH-Guard
@dataclass(frozen=True)
class MHGuardCheckpointInputV2:
    adapter_id: str
    view_id: str
    actor_ids: Tuple[str, ...]
    role_vocabulary: Tuple[str, ...]
    projection: str
    relation_mode: str
    actor_current_source_values: torch.Tensor   # [N, Scur, D]
    actor_current_source_mask: torch.Tensor     # [N, Scur]
    actor_current_source_index: torch.Tensor    # [N, Scur]
    actor_history_source_values: torch.Tensor   # [N, Shist, D]
    actor_history_source_mask: torch.Tensor     # [N, Shist]
    actor_history_source_index: torch.Tensor    # [N, Shist]
    arc_index_src_dst: torch.Tensor             # [2, A]
    arc_source_values: torch.Tensor             # [A, H, D]
    arc_source_mask: torch.Tensor               # [A, H]
    arc_source_index: torch.Tensor              # [A, H]
    actor_role_index: torch.Tensor              # [N]
    sender_role_index: torch.Tensor             # [A]
    receiver_role_index: torch.Tensor           # [A]
    outgoing_receiver_role_counts: torch.Tensor  # [N, R] float32, actual delivery events
    actor_scorable_mask: torch.Tensor           # [N]


def adapt_mh_v2(view: AgentRoundGraphViewV2, relation_mode: str) -> MHGuardCheckpointInputV2:
    if relation_mode not in RELATION_MODES:
        raise ValueError(f"relation arms are exactly {RELATION_MODES}; {relation_mode!r} is not registered (R2 removed)")
    role = view.actor_public_role_index          # MH's declared budget; raises on a redacted view
    X = view.source_embedding_unit
    cv, cm, ci = pad_bags(X, view.actor_current_source_indices.bags())
    hv, hm, hi = pad_bags(X, view.actor_history_source_indices.bags())
    av, am, aidx = pad_bags(X, view.arc_history_source_indices.bags())
    arc = view.arc_index_src_dst
    R = len(view.role_vocabulary)
    counts = torch.zeros((view.n_actors, R), dtype=torch.float32)
    recv_role = role.index_select(0, view.delivery_receiver_index)
    counts.index_put_((view.delivery_sender_index, recv_role), torch.ones(view.delivery_sender_index.numel()), accumulate=True)
    return MHGuardCheckpointInputV2(MH_ADAPTER_ID, view.view_id, tuple(view.actor_ids), tuple(view.role_vocabulary),
                                    "unit", relation_mode, cv, cm, ci, hv, hm, hi, arc.clone(), av, am, aidx,
                                    role.clone(), role.index_select(0, arc[0]), role.index_select(0, arc[1]),
                                    counts, view.actor_scorable_mask.clone())
