"""Batched MH forward (user decision 2026-09-17: stop the running P8.1 stage and implement this): the per-graph training loop spent
~99 % of an update on Python / kernel-launch / copy overhead (record §21: 1.2 s per update, of which the arithmetic is
< 1 ms). ``merge_inputs`` concatenates the checkpoint inputs of many graphs into ONE MHGuardCheckpointInputV2 with a
graph index per actor (arc indices offset, bags padded to the batch maximum); the model computes the global view per
graph from that index, so every per-actor quantity equals the per-graph forward (tests/p5p7/test_p8j1_batching.py).
``split_output`` slices the merged ModelOutput back into per-graph outputs for the unchanged loss."""
from __future__ import annotations

from dataclasses import replace
from typing import List, Sequence, Tuple

import torch

from mhguard.view_v2.adapters import MHGuardCheckpointInputV2
from mhguard.view_v2.loaders import PAD

from .model import ModelOutput


def _pad_cat(values: Sequence[torch.Tensor], masks: Sequence[torch.Tensor], indices: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[n_i, L_i, D] pieces -> [sum n_i, max L_i, D] (zero / False / PAD beyond each piece's own length)."""
    n = sum(int(v.shape[0]) for v in values)
    L = max(int(v.shape[1]) for v in values)
    D = int(values[0].shape[2])
    out = torch.zeros((n, L, D), dtype=values[0].dtype)
    mask = torch.zeros((n, L), dtype=torch.bool)
    index = torch.full((n, L), PAD, dtype=torch.int64)
    at = 0
    for v, m, ix in zip(values, masks, indices):
        k, l = int(v.shape[0]), int(v.shape[1])
        out[at:at + k, :l] = v
        mask[at:at + k, :l] = m
        index[at:at + k, :l] = ix
        at += k
    return out, mask, index


def merge_inputs(items: Sequence[MHGuardCheckpointInputV2]) -> Tuple[MHGuardCheckpointInputV2, torch.Tensor, List[int], List[int]]:
    """-> (merged input, graph_index [N_total] int64, actor counts per graph, arc counts per graph)."""
    if not items:
        raise ValueError("merge_inputs needs at least one graph")
    first = items[0]
    for m in items[1:]:
        if (m.role_vocabulary, m.projection, m.relation_mode, m.adapter_id) != (first.role_vocabulary, first.projection, first.relation_mode, first.adapter_id):
            raise ValueError("merge_inputs: graphs must share role vocabulary, projection, relation mode and adapter")
    n_actors = [int(m.actor_role_index.shape[0]) for m in items]
    n_arcs = [int(m.arc_index_src_dst.shape[1]) for m in items]
    offsets = torch.tensor([0] + n_actors[:-1], dtype=torch.int64).cumsum(0)
    cur = _pad_cat([m.actor_current_source_values for m in items], [m.actor_current_source_mask for m in items], [m.actor_current_source_index for m in items])
    hist = _pad_cat([m.actor_history_source_values for m in items], [m.actor_history_source_mask for m in items], [m.actor_history_source_index for m in items])
    arc = _pad_cat([m.arc_source_values for m in items], [m.arc_source_mask for m in items], [m.arc_source_index for m in items])
    arc_index = torch.cat([m.arc_index_src_dst + int(off) for m, off in zip(items, offsets.tolist())], dim=1)
    graph_index = torch.cat([torch.full((k,), g, dtype=torch.int64) for g, k in enumerate(n_actors)])
    merged = replace(first,
                     view_id="|".join(m.view_id for m in items), actor_ids=tuple(a for m in items for a in m.actor_ids),
                     actor_current_source_values=cur[0], actor_current_source_mask=cur[1], actor_current_source_index=cur[2],
                     actor_history_source_values=hist[0], actor_history_source_mask=hist[1], actor_history_source_index=hist[2],
                     arc_index_src_dst=arc_index, arc_source_values=arc[0], arc_source_mask=arc[1], arc_source_index=arc[2],
                     actor_role_index=torch.cat([m.actor_role_index for m in items]),
                     sender_role_index=torch.cat([m.sender_role_index for m in items]), receiver_role_index=torch.cat([m.receiver_role_index for m in items]),
                     outgoing_receiver_role_counts=torch.cat([m.outgoing_receiver_role_counts for m in items]),
                     actor_scorable_mask=torch.cat([m.actor_scorable_mask for m in items]))
    return merged, graph_index, n_actors, n_arcs


ARC_VIEWS = ("v_e", "h_e")


def split_output(out: ModelOutput, n_actors: Sequence[int], n_arcs: Sequence[int]) -> List[ModelOutput]:
    """Per-graph ModelOutputs (views sliced by actor or arc counts); slices keep the autograd graph."""
    res: List[ModelOutput] = []
    a = e = 0
    n_tot, e_tot = sum(n_actors), sum(n_arcs)
    for k, na in zip(n_actors, n_arcs):
        sl, se = slice(a, a + k), slice(e, e + na)
        views = {}
        for name, t in out.views.items():                # per-actor / per-arc tensors are sliced; scalar flags (baseline families) pass through
            if not isinstance(t, torch.Tensor) or t.dim() == 0:
                views[name] = t
            elif name in ARC_VIEWS or (int(t.shape[0]) == e_tot and e_tot != n_tot):
                views[name] = t[se]
            else:
                views[name] = t[sl]
        res.append(ModelOutput(out.z[sl], None if out.p is None else out.p[sl], out.scorable[sl], out.view_mask[sl], None if out.gate is None else out.gate[sl], out.u[sl], views))
        a += k
        e += na
    return res
