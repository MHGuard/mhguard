"""Ragged-to-padded loaders with exact membership round-trip (P5/7 §2.1).

Dynamic padding to the batch maximum only; no fixed cap, no sampling, no
overflow drop. Every padded tensor carries a boolean mask and an int64 index
tensor (``-1`` on padding) so the source-index membership round-trips exactly
(``unpad_bags(pad_bags(...)) == bags``). Empty bags stay empty (all-False row).
Values are float32, masks bool, indices int64.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

PAD = -1


def pad_bags(values: torch.Tensor, bags: Sequence[Sequence[int]], length: int | None = None
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """values [G, D]; bags = n index lists -> (padded [n, L, D], mask [n, L], index [n, L])."""
    n = len(bags)
    L = max([len(b) for b in bags] + [1]) if length is None else max(length, 1)
    if any(len(b) > L for b in bags):
        raise ValueError("requested padding length is shorter than a bag")
    D = int(values.shape[1])
    out = torch.zeros((n, L, D), dtype=torch.float32)
    mask = torch.zeros((n, L), dtype=torch.bool)
    index = torch.full((n, L), PAD, dtype=torch.int64)
    for i, b in enumerate(bags):
        if b:
            idx = torch.tensor(list(b), dtype=torch.int64)
            out[i, :len(b)] = values.index_select(0, idx).to(torch.float32)
            mask[i, :len(b)] = True
            index[i, :len(b)] = idx
    return out, mask, index


def unpad_bags(index: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
    if index.shape != mask.shape:
        raise ValueError("index/mask shape mismatch")
    out = []
    for i in range(index.shape[0]):
        row = index[i][mask[i]]
        if bool((index[i][~mask[i]] != PAD).any()):
            raise ValueError("padding slot carries a real index")
        out.append(row.tolist())
    return out


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[n, L, D] x [n, L] -> [n, D]; empty rows give zeros (caller keeps them masked)."""
    m = mask.to(values.dtype).unsqueeze(-1)
    s = (values * m).sum(dim=1)
    cnt = m.sum(dim=1).clamp(min=1.0)
    return s / cnt


@dataclass(frozen=True)
class CollatedBags:
    """A batch of graphs' bag tensors concatenated along the item axis with per-item offsets."""
    values: torch.Tensor      # [sum n_i, L_batch, D]
    mask: torch.Tensor        # [sum n_i, L_batch]
    index: torch.Tensor       # [sum n_i, L_batch] indices into each graph's OWN value table, -1 pad
    item_offsets: torch.Tensor  # [B+1]
    graph_of_item: torch.Tensor  # [sum n_i]


def collate_bags(per_graph: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> CollatedBags:
    L = max([int(v.shape[1]) for v, _, _ in per_graph] + [1])
    vals, masks, idxs, offs, gid = [], [], [], [0], []
    for g, (v, m, i) in enumerate(per_graph):
        n, l, D = v.shape
        pv = torch.zeros((n, L, D), dtype=torch.float32)
        pm = torch.zeros((n, L), dtype=torch.bool)
        pi = torch.full((n, L), PAD, dtype=torch.int64)
        pv[:, :l], pm[:, :l], pi[:, :l] = v, m, i
        vals.append(pv)
        masks.append(pm)
        idxs.append(pi)
        offs.append(offs[-1] + n)
        gid.append(torch.full((n,), g, dtype=torch.int64))
    return CollatedBags(torch.cat(vals) if vals else torch.zeros((0, L, 0)), torch.cat(masks) if masks else torch.zeros((0, L), dtype=torch.bool),
                        torch.cat(idxs) if idxs else torch.zeros((0, L), dtype=torch.int64),
                        torch.tensor(offs, dtype=torch.int64), torch.cat(gid) if gid else torch.zeros((0,), dtype=torch.int64))


def uncollate_bags(c: CollatedBags) -> List[List[List[int]]]:
    out = []
    o = c.item_offsets.tolist()
    for g in range(len(o) - 1):
        out.append(unpad_bags(c.index[o[g]:o[g + 1]], c.mask[o[g]:o[g + 1]]))
    return out


def offset_edge_index(edge_indices: Sequence[torch.Tensor], node_counts: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate per-graph [2, E_g] edge indices with node offsets; returns (edge_index, edge_graph)."""
    parts, gid, off = [], [], 0
    for g, (ei, n) in enumerate(zip(edge_indices, node_counts)):
        parts.append(ei + off)
        gid.append(torch.full((int(ei.shape[1]),), g, dtype=torch.int64))
        off += n
    if not parts:
        return torch.zeros((2, 0), dtype=torch.int64), torch.zeros((0,), dtype=torch.int64)
    return torch.cat(parts, dim=1), torch.cat(gid)
