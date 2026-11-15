"""Causal checkpoint graph G^(c) = (V, E_<=c, X_<=c, rho) (Stage B2, S5).

A ``Checkpoint`` fixes a causal cutoff. ``build_checkpoint_graph`` selects
only the delivery events that are causally visible at that cutoff (``E_<=c``)
and produces, per agent, a self view / arc history / arc fusion / neighbor
view / global view, plus a raw concatenation ``[self, neighbor, global]``
("z assembly hook") ready to be handed to a relation arm's ``transform``
(see ``relation_arms.py``) -- this module never applies a relation arm or a
learned transform itself, and it never L2-normalizes anything.

``coordination_round_id`` and ``logical_order`` are used ONLY for causal
slicing (choosing which rows are in ``E_<=c``) -- there is no round
embedding, no round-conditioned feature, and no per-round branch in the
computed vectors anywhere in this module.

CheckpointKind:

* ``logical_order`` (primary) -- cutoff is an explicit ``logical_order``
  value ``c``; a delivery row is visible iff its own ``logical_order <= c``.
  A source utterance's own "generation order" (used for the self view) is
  the MINIMUM ``logical_order`` across all delivery rows that share its
  ``source_utterance_id`` -- generation necessarily precedes every one of
  its fan-out deliveries, and the earliest delivery event minted for it is
  the earliest causally-valid record of when it existed. This minimum is
  read from the FULL ``delivery_table`` (not the cutoff-filtered subset):
  it only fixes a per-source comparison THRESHOLD, and comparing that
  threshold against ``c`` cannot leak any future EMBEDDING content -- it
  only decides inclusion/exclusion, exactly like the cutoff itself.
* ``final_run`` -- no cutoff at all: every row in the supplied tables is
  visible. (Callers are expected to have already scoped ``source_table`` /
  ``delivery_table`` to one run, matching Stage B1's ``normalize()``
  contract; this module does not filter by ``run_id`` itself.)
* ``round_end`` -- GATED. Constructing a ``round_end`` ``Checkpoint`` always
  raises ``RoundEndCheckpointUnavailable``: the realized-round distribution
  has not been measured in a governed collection in this mock-first stage.
  This is a recorded runtime fact, not a placeholder for a future flag.
  ``coordination_round_id`` maps to ``Engine.current_iteration`` but stays
  provenance-only -- it is never read to select or condition on a round
  boundary anywhere in this module.

Agent observability: an agent with no source utterance visible at the
checkpoint gets ``observability="NO_OBSERVATION"``, ``scorable=False``, and
``self_view=None`` -- NEVER a zero embedding standing in for "nothing was
said". Downstream code must check ``scorable`` and skip such agents;
``concat_view`` is also ``None`` for them so there is no vector to
accidentally consume. (``neighbor_view`` / ``global_view`` MAY still be
computed for an unscorable agent -- e.g. it may already have received
deliveries even though it has not yet spoken -- but they never substitute
for the missing self view in ``concat_view``, which stays ``None`` exactly
when ``self_view`` is ``None``.)
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from .encoder_cache import EmbeddingCache

OBS_OBSERVED = "OBSERVED"
OBS_NO_OBSERVATION = "NO_OBSERVATION"


class GraphCheckpointError(ValueError):
    """Base class for graph_checkpoint construction failures. Fail closed."""


class RoundEndCheckpointUnavailable(GraphCheckpointError):
    """round_end checkpoints are gated and unconditionally unavailable.

    The realized-round distribution has not been measured in a governed
    collection in this mock-first stage. ``coordination_round_id`` maps to
    ``Engine.current_iteration`` but stays provenance-only: it is never used
    for round-conditioned slicing or embedding anywhere in this module.
    """


class CheckpointKind:
    """Namespaced string constants for checkpoint kinds (no bare enum.Enum
    to match this package's plain-string-constant style, see
    ``terminology.py``)."""

    LOGICAL_ORDER = "logical_order"
    FINAL_RUN = "final_run"
    ROUND_END = "round_end"
    ALL: Tuple[str, ...] = (LOGICAL_ORDER, FINAL_RUN, ROUND_END)


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    """One causal cutoff specification.

    ``encoder_spec_hash`` is required only when ``build_checkpoint_graph``'s
    ``embedding_cache_or_vectors`` argument is an ``EmbeddingCache`` (as
    opposed to a plain ``source_utterance_id -> vector`` mapping).
    """

    kind: str
    cutoff_logical_order: Optional[int] = None
    encoder_spec_hash: Optional[str] = None
    coordination_round_id: Optional[int] = None  # provenance-only, never read for slicing

    def __post_init__(self) -> None:
        if self.kind not in CheckpointKind.ALL:
            raise GraphCheckpointError(
                f"unknown checkpoint kind {self.kind!r}; must be one of "
                f"{CheckpointKind.ALL}")
        if self.kind == CheckpointKind.ROUND_END:
            raise RoundEndCheckpointUnavailable(
                "round_end checkpoints are gated: the realized-round "
                "distribution has not been measured in a governed "
                "collection. coordination_round_id stays provenance-only "
                "(it maps to Engine.current_iteration) and is never used "
                "for round-conditioned slicing or embedding.")
        if self.kind == CheckpointKind.LOGICAL_ORDER:
            value = self.cutoff_logical_order
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GraphCheckpointError(
                    "a logical_order checkpoint requires "
                    f"cutoff_logical_order to be an int >= 0, got {value!r}")


@dataclasses.dataclass(frozen=True)
class AgentView:
    agent_id: str
    role_id: Optional[str]
    observability: str
    scorable: bool
    self_view: Optional[torch.Tensor]
    neighbor_view: Optional[torch.Tensor]
    global_view: Optional[torch.Tensor]
    #: keyed by (sender_agent_id, receiver_agent_id) where receiver_agent_id
    #: is always this agent -- receiver-specific, one tuple per distinct
    #: sender, holding one vector per delivery on that arc.
    arc_history: Mapping[Tuple[str, str], Tuple[torch.Tensor, ...]]
    #: same keys as arc_history, one fused (mean) vector per arc.
    arc_fusion: Mapping[Tuple[str, str], torch.Tensor]
    #: [self, neighbor, global] concatenation, ready for a relation arm's
    #: transform(); None exactly when self_view is None.
    concat_view: Optional[torch.Tensor]


@dataclasses.dataclass(frozen=True)
class CheckpointGraph:
    checkpoint: Checkpoint
    dim: int
    agent_ids: Tuple[str, ...]
    agent_views: Mapping[str, AgentView]
    unique_arcs: Tuple[Tuple[str, str], ...]
    deliveries_per_arc: Mapping[Tuple[str, str], int]
    deliveries_per_receiver_role: Mapping[str, int]
    #: mean of scorable agents' self views; None if no agent is scorable yet.
    global_view: Optional[torch.Tensor]


def _as_tensor(vector: Any) -> torch.Tensor:
    if isinstance(vector, torch.Tensor):
        return vector.to(dtype=torch.float32)
    return torch.as_tensor(list(vector), dtype=torch.float32)


def _resolve_get_vector(embedding_cache_or_vectors: Any, checkpoint: Checkpoint):
    if isinstance(embedding_cache_or_vectors, EmbeddingCache):
        spec_hash = checkpoint.encoder_spec_hash
        if not spec_hash:
            raise GraphCheckpointError(
                "checkpoint.encoder_spec_hash is required when "
                "embedding_cache_or_vectors is an EmbeddingCache")
        cache = embedding_cache_or_vectors

        def get_vector(source_utterance_id: str) -> torch.Tensor:
            return _as_tensor(cache.get(source_utterance_id, spec_hash))

        return get_vector

    if isinstance(embedding_cache_or_vectors, Mapping):
        vectors = embedding_cache_or_vectors

        def get_vector(source_utterance_id: str) -> torch.Tensor:
            return _as_tensor(vectors[source_utterance_id])

        return get_vector

    raise GraphCheckpointError(
        "embedding_cache_or_vectors must be an EmbeddingCache or a mapping "
        "of source_utterance_id -> vector, got "
        f"{type(embedding_cache_or_vectors).__name__}")


def _resolve_role(agent_id: str, role_lookup_or_none: Any) -> Optional[str]:
    if role_lookup_or_none is None:
        return None
    if getattr(role_lookup_or_none, "role_blind", False):
        return None
    return role_lookup_or_none.lookup(agent_id)


def build_checkpoint_graph(
    source_table: Mapping[str, dict],
    delivery_table: Mapping[str, dict],
    embedding_cache_or_vectors: Any,
    role_lookup_or_none: Any,
    checkpoint: Checkpoint,
) -> CheckpointGraph:
    """Build G^(c) for one causal checkpoint. See module docstring."""
    if checkpoint.kind == CheckpointKind.ROUND_END:
        # Checkpoint.__post_init__ already refuses this at construction; this
        # second check makes build_checkpoint_graph itself fail closed too,
        # in case a caller ever constructs a Checkpoint some other way.
        raise RoundEndCheckpointUnavailable(
            "round_end checkpoints are gated and unavailable in this stage")

    get_vector = _resolve_get_vector(embedding_cache_or_vectors, checkpoint)

    if not source_table:
        raise GraphCheckpointError(
            "cannot infer an embedding dimension from an empty source_table")
    dim = int(get_vector(next(iter(source_table))).shape[-1])

    cutoff = (checkpoint.cutoff_logical_order
              if checkpoint.kind == CheckpointKind.LOGICAL_ORDER else None)

    # Per-source generation order: minimum logical_order across ALL of a
    # source's delivery rows (see module docstring).
    source_gen_order: Dict[str, int] = {}
    for row in delivery_table.values():
        source_id = row["source_utterance_id"]
        order = row["logical_order"]
        if source_id not in source_gen_order or order < source_gen_order[source_id]:
            source_gen_order[source_id] = order

    def _source_included(source_id: str) -> bool:
        if cutoff is None:
            return True
        order = source_gen_order.get(source_id)
        return order is not None and order <= cutoff

    filtered_delivery_rows = [
        row for row in delivery_table.values()
        if cutoff is None or row["logical_order"] <= cutoff
    ]

    # Agent roster: prefer role_lookup's full manifest (static, known from
    # topology config, unaffected by causal cutoff or by which future
    # deliveries happen to be present in the input tables); fall back to
    # every sender/receiver actually seen in the (unfiltered) tables only
    # when no role_lookup is supplied (the role-blind ablation).
    agent_id_set: set = set()
    if role_lookup_or_none is not None:
        agent_id_set.update(role_lookup_or_none.roles.keys())
    else:
        for row in delivery_table.values():
            agent_id_set.add(row["sender_agent_id"])
            agent_id_set.add(row["receiver_agent_id"])
        for row in source_table.values():
            agent_id_set.add(row["sender_agent_id"])
    agent_ids: Tuple[str, ...] = tuple(sorted(agent_id_set))

    # Self view: mean over UNIQUE source utterances generated by the agent,
    # each source counted once, never per-delivery.
    self_sources: Dict[str, list] = {agent_id: [] for agent_id in agent_ids}
    for source_id, row in source_table.items():
        if not _source_included(source_id):
            continue
        self_sources.setdefault(row["sender_agent_id"], []).append(source_id)

    self_views: Dict[str, Optional[torch.Tensor]] = {}
    for agent_id in agent_ids:
        sources = sorted(self_sources.get(agent_id, ()))
        if not sources:
            self_views[agent_id] = None
            continue
        stacked = torch.stack([get_vector(s) for s in sources], dim=0)
        self_views[agent_id] = stacked.mean(dim=0)

    # Arc history / fusion, receiver-specific: a k-receiver fan-out
    # contributes k separate (sender, receiver) arcs, one per receiver.
    arcs_into: Dict[str, Dict[str, list]] = {}
    deliveries_per_arc: Dict[Tuple[str, str], int] = {}
    deliveries_per_receiver_role: Dict[str, int] = {}
    for row in filtered_delivery_rows:
        sender = row["sender_agent_id"]
        receiver = row["receiver_agent_id"]
        vector = get_vector(row["source_utterance_id"])
        arcs_into.setdefault(receiver, {}).setdefault(sender, []).append(vector)
        arc_key = (sender, receiver)
        deliveries_per_arc[arc_key] = deliveries_per_arc.get(arc_key, 0) + 1
        receiver_role = row["receiver_role_id"]
        deliveries_per_receiver_role[receiver_role] = (
            deliveries_per_receiver_role.get(receiver_role, 0) + 1)

    unique_arcs: Tuple[Tuple[str, str], ...] = tuple(sorted(deliveries_per_arc.keys()))

    arc_fusion_into: Dict[str, Dict[str, torch.Tensor]] = {}
    for receiver, senders in arcs_into.items():
        arc_fusion_into[receiver] = {
            sender: torch.stack(vectors, dim=0).mean(dim=0)
            for sender, vectors in senders.items()
        }

    # Neighbor view: normalized (mean) aggregation over UNIQUE actual
    # directed arcs into the agent -- one contribution per distinct sender,
    # regardless of how many deliveries occurred over that arc.
    neighbor_views: Dict[str, Optional[torch.Tensor]] = {}
    for agent_id in agent_ids:
        fused = arc_fusion_into.get(agent_id, {})
        if not fused:
            neighbor_views[agent_id] = None
            continue
        ordered = [fused[sender] for sender in sorted(fused.keys())]
        neighbor_views[agent_id] = torch.stack(ordered, dim=0).mean(dim=0)

    scorable_self_views = [
        self_views[agent_id] for agent_id in agent_ids
        if self_views[agent_id] is not None
    ]
    global_view = (
        torch.stack(scorable_self_views, dim=0).mean(dim=0)
        if scorable_self_views else None
    )

    agent_views: Dict[str, AgentView] = {}
    for agent_id in agent_ids:
        self_view = self_views[agent_id]
        scorable = self_view is not None
        observability = OBS_OBSERVED if scorable else OBS_NO_OBSERVATION
        neighbor_view = neighbor_views.get(agent_id)

        arc_history = {
            (sender, agent_id): tuple(vectors)
            for sender, vectors in arcs_into.get(agent_id, {}).items()
        }
        arc_fusion = {
            (sender, agent_id): vector
            for sender, vector in arc_fusion_into.get(agent_id, {}).items()
        }

        concat_view: Optional[torch.Tensor]
        if scorable:
            neighbor_component = (
                neighbor_view if neighbor_view is not None else torch.zeros(dim))
            global_component = (
                global_view if global_view is not None else torch.zeros(dim))
            concat_view = torch.cat(
                [self_view, neighbor_component, global_component], dim=-1)
        else:
            concat_view = None

        agent_views[agent_id] = AgentView(
            agent_id=agent_id,
            role_id=_resolve_role(agent_id, role_lookup_or_none),
            observability=observability,
            scorable=scorable,
            self_view=self_view,
            neighbor_view=neighbor_view,
            global_view=global_view,
            arc_history=arc_history,
            arc_fusion=arc_fusion,
            concat_view=concat_view,
        )

    return CheckpointGraph(
        checkpoint=checkpoint,
        dim=dim,
        agent_ids=agent_ids,
        agent_views=agent_views,
        unique_arcs=unique_arcs,
        deliveries_per_arc=deliveries_per_arc,
        deliveries_per_receiver_role=deliveries_per_receiver_role,
        global_view=global_view,
    )


__all__ = [
    "OBS_OBSERVED", "OBS_NO_OBSERVATION", "GraphCheckpointError",
    "RoundEndCheckpointUnavailable", "CheckpointKind", "Checkpoint",
    "AgentView", "CheckpointGraph", "build_checkpoint_graph",
]
