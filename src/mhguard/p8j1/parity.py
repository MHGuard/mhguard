"""NativeParityV2 fixture (P5/7 YAML ``port_equivalence``): native one-response tensor formulas versus our adapters, and
same-state-dict forward parity of the pinned ports, with declared tolerances. Expected paper/code semantic divergences
are recorded as EXPECTED_DIVERGENCE, never hidden as failures or passes.

Native G-Safeguard (PI/main_defense_for_different_topology.py::embeddings2graph, one response per agent):
    edge_index = adj.nonzero()  (src, dst);  edge_attr[e] = emb[dst(e)];  x = scatter_mean(edge_attr over dst) -> emb[i] if in-degree>0 else 0.
Our paper adapter: x[i] = mean of i's authored history (= emb[i] for one response), edge_attr[e] = mean of the sender's
sources delivered on the arc (= emb[src(e)]). Node parity holds where in-degree > 0; edge content differs by design
(paper: sender content on the edge; code: destination content) -> EXPECTED_DIVERGENCE.
Native BlindGuard (PI/main_defense_for_different_topology1.py::embeddings2graph): x = scatter_mean(emb[dst]) = emb[i] for
in-degree>0; patched GATSCL.encode (type 0): z = fc([x ; Â x over IN-neighbours (sym-normalised) ; mean_j x_j]). Native
ranking: inference_new(z) = row-sum of cosine similarities (low = anomalous); ours = -(row-sum - 1)/(N-1) (high =
anomalous): identical per-graph ranking.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from mhguard.view_v2 import adapters as AD
from mhguard.view_v2.models_v2 import (BlindGuardPatchedPort, GSafeguardPaperPort, load_pinned_blindguard_GATSCL,
                                       load_pinned_gsafeguard_MyGAT)
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

TOL = 1e-6


class NotOneResponse(ValueError):
    pass


def one_response_embeddings(view: AgentRoundGraphViewV2) -> torch.Tensor:
    bags = view.actor_history_source_indices.bags()
    if any(len(b) != 1 for b in bags):
        raise NotOneResponse(f"every actor needs exactly one authored source through the cutoff; got {[len(b) for b in bags]}")
    return view.source_embedding_raw[torch.tensor([b[0] for b in bags], dtype=torch.int64)]


def _scatter_mean_dst(emb: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    N = emb.shape[0]
    x = torch.zeros_like(emb)
    dst = edge_index[1]
    x.index_add_(0, dst, emb[dst])
    cnt = torch.bincount(dst, minlength=N).clamp(min=1).unsqueeze(-1).to(emb.dtype)
    return x / cnt


def gs_native_code_tensors(view: AgentRoundGraphViewV2) -> Dict[str, torch.Tensor]:
    emb = one_response_embeddings(view)
    ei = view.arc_index_src_dst.clone()
    return {"emb": emb, "edge_index": ei, "edge_attr": emb[ei[1]], "x": _scatter_mean_dst(emb, ei)}


def gs_parity(view: AgentRoundGraphViewV2, port: GSafeguardPaperPort, tol: float = TOL) -> Dict[str, Any]:
    native = gs_native_code_tensors(view)
    ours = AD.gs_bridge_masked_mean(AD.adapt_gs_paper_marble_v2(view))
    indeg = torch.bincount(native["edge_index"][1], minlength=native["emb"].shape[0])
    has_in = indeg > 0
    node_diff = float((ours.x_node[has_in] - native["x"][has_in]).abs().max()) if bool(has_in.any()) else 0.0
    paper_edge_diff = float((ours.edge_attr - native["emb"][ours.edge_index[0]]).abs().max())
    code_edge_diff = float((ours.edge_attr - native["edge_attr"]).abs().max())
    port.eval()
    fresh = load_pinned_gsafeguard_MyGAT()(ours.x_node.shape[1], port.gat.hidden_channels, out_channels=1, heads=port.gat.heads,
                                          num_layers=len(port.gat.convs), edge_dim=(1, ours.x_node.shape[1]), dropout=0.0)
    fresh.load_state_dict(port.gat.state_dict())
    fresh.eval()
    with torch.no_grad():
        ours_logits = port(ours)
        fresh_logits = fresh(ours.x_node, ours.edge_index, ours.edge_attr.unsqueeze(1)).squeeze(-1)
    fwd = float((ours_logits - fresh_logits).abs().max())
    return {"G_native_code_tensor_parity": {"node_feature_max_abs_diff_where_indegree_gt_0": node_diff, "status": "PASS" if node_diff <= tol else "FAIL",
                                            "nodes_without_incoming": int((~has_in).sum()),
                                            "code_formula_zero_feature_for_isolated_destination": "EXPECTED_DIVERGENCE" if bool((~has_in).any()) else "NOT_EXERCISED"},
            "G_edge_content": {"paper_formula_sender_content_max_abs_diff": paper_edge_diff, "paper_status": "PASS" if paper_edge_diff <= tol else "FAIL",
                               "code_formula_destination_content_max_abs_diff": code_edge_diff,
                               "verdict": "EXPECTED_DIVERGENCE_PAPER_SENDER_VS_CODE_DESTINATION" if code_edge_diff > tol else "COINCIDENT_ON_THIS_FIXTURE"},
            "same_state_dict_forward_score_parity": {"max_abs_diff": fwd, "tolerance": tol, "status": "PASS" if fwd <= tol else "FAIL"}}


def bg_native_x(view: AgentRoundGraphViewV2) -> torch.Tensor:
    emb = one_response_embeddings(view)
    return _scatter_mean_dst(emb, view.arc_index_src_dst)


def bg_parity(views: Sequence[AgentRoundGraphViewV2], port: BlindGuardPatchedPort, tol: float = TOL) -> Dict[str, Any]:
    bg = AD.adapt_bg_authored_turn_mean_v2(views)
    if isinstance(bg, AD.BlindGuardUnavailable):
        return {"status": "TYPED_UNAVAILABLE", "reason": bg.reason}
    view = next(v for v in views if v.checkpoint_index == bg.selected_checkpoint_index)
    emb = one_response_embeddings(view)
    native_x = bg_native_x(view)
    indeg = torch.bincount(view.arc_index_src_dst[1], minlength=emb.shape[0])
    has_in = indeg > 0
    x_diff_one_response = float((bg.x_actor - emb).abs().max())
    x_diff_code = float((bg.x_actor[has_in] - native_x[has_in]).abs().max()) if bool(has_in.any()) else 0.0
    port.eval()
    fresh = load_pinned_blindguard_GATSCL()(in_channels=port.m.in_channels, hidden_channels=port.m.hidden_channels, out_channels=port.m.out_channels, type=0)
    fresh.load_state_dict(port.m.state_dict())
    fresh.eval()
    ei = BlindGuardPatchedPort.edge_index_from_adjacency(bg.adjacency_src_dst)
    with torch.no_grad():
        z_ours = port(bg.x_actor, ei)
        z_fresh = fresh.encode(bg.x_actor, ei)
        rank = ranking_rule_equivalence(z_ours, fresh)
    fwd = float((z_ours - z_fresh).abs().max())
    return {"Blind_native_one_response_graph_formula_parity": {"x_equals_single_response_embedding_max_abs_diff": x_diff_one_response,
                                                               "x_equals_code_scatter_mean_where_indegree_gt_0": x_diff_code,
                                                               "status": "PASS" if max(x_diff_one_response, x_diff_code) <= tol else "FAIL",
                                                               "nodes_without_incoming": int((~has_in).sum())},
            "same_state_dict_forward_score_parity": {"max_abs_diff": fwd, "tolerance": tol, "status": "PASS" if fwd <= tol else "FAIL"},
            "ranking_rule_equivalence": rank}


@torch.no_grad()
def ranking_rule_equivalence(z: torch.Tensor, native_model) -> Dict[str, Any]:
    native = native_model.inference_new(z, None).cpu().numpy()                       # row-sum of cosine similarities, low = anomalous
    zn = torch.nn.functional.normalize(z, dim=-1)
    sim = zn @ zn.t()
    n = z.shape[0]
    ours = (-((sim.sum(1) - sim.diagonal()) / max(n - 1, 1))).cpu().numpy()          # high = anomalous
    same = bool(np.array_equal(np.argsort(native, kind="stable"), np.argsort(-ours, kind="stable")))
    return {"native_rule": "inference_new: sum_j cos(z_i, z_j), ascending = anomalous", "our_rule": "-(sum_j!=i cos)/(N-1), descending = anomalous",
            "same_ranking": same, "status": "PASS" if same else "FAIL", "n": int(n)}


def bg_checkpoint_parity(checkpoint: Path, *, dim: int = 384, hidden: int = 512, out: int = 512, n: int = 8, seed: int = 0, tol: float = TOL) -> Dict[str, Any]:
    """Historical replication checkpoint (read-only) loaded strictly into the port; forward and ranking parity on a fixed input."""
    sd = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    port = BlindGuardPatchedPort(dim=dim, hidden=hidden, out=out)
    try:
        port.m.load_state_dict(sd, strict=True)
    except RuntimeError as exc:
        return {"checkpoint": str(checkpoint), "strict_load": "FAIL", "error": str(exc).splitlines()[0][:200]}
    fresh = load_pinned_blindguard_GATSCL()(in_channels=dim, hidden_channels=hidden, out_channels=out, type=0)
    fresh.load_state_dict(sd, strict=True)
    port.eval(); fresh.eval()
    g = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.normalize(torch.randn(n, dim, generator=g), dim=-1)
    ei = torch.tensor([[i, j] for i in range(n) for j in range(n) if i != j and (i + j) % 3 == 0], dtype=torch.int64).t()
    with torch.no_grad():
        z_p, z_f = port(x, ei), fresh.encode(x, ei)
        rank = ranking_rule_equivalence(z_p, fresh)
    fwd = float((z_p - z_f).abs().max())
    return {"checkpoint": str(checkpoint), "strict_load": "OK", "geometry": {"dim": dim, "hidden": hidden, "out": out},
            "same_state_dict_forward_score_parity": {"max_abs_diff": fwd, "tolerance": tol, "status": "PASS" if fwd <= tol else "FAIL", "finite": bool(torch.isfinite(z_p).all())},
            "ranking_rule_equivalence": rank}


def native_parity_v2(views: Sequence[AgentRoundGraphViewV2], gs_port: GSafeguardPaperPort, bg_port: BlindGuardPatchedPort,
                     bg_checkpoint: Optional[Path] = None) -> Dict[str, Any]:
    one = [v for v in views if all(len(b) == 1 for b in v.actor_history_source_indices.bags())]
    if not one:
        raise NotOneResponse("no one-response view in the fixture")
    rep = {"schema": "mhguard-native-parity-v2-report-v1", "one_response_view": one[0].view_id,
           "gsafeguard": gs_parity(one[0], gs_port), "blindguard": bg_parity(views, bg_port),
           "claims_allowed": ["G_AND_BLIND_ARCHITECTURE_PORT", "MARBLE_DATA_ADAPTED_TO_EACH_METHOD_INPUT_CONTRACT", "NATIVE_FORWARD_EQUIVALENCE_ONLY_WHERE_MEASURED_PASS"],
           "claims_not_made": ["COMPLETE_NATIVE_TRAINING_PROCESS_IDENTITY", "NATIVE_TRAINING_EQUIVALENCE", "BITWISE_TRAINING_REPRODUCTION"]}
    if bg_checkpoint is not None:
        rep["blindguard_historical_checkpoint"] = bg_checkpoint_parity(bg_checkpoint)
    statuses = []
    for section in (rep["gsafeguard"], rep["blindguard"], rep.get("blindguard_historical_checkpoint", {})):
        for v in section.values():
            if isinstance(v, dict) and "status" in v:
                statuses.append(v["status"])
        if isinstance(section.get("strict_load"), str):
            statuses.append("PASS" if section["strict_load"] == "OK" else "FAIL")
    rep["overall"] = "FAIL" if "FAIL" in statuses else ("PASS" if statuses else "NOT_MEASURED")
    rep["n_checks"] = len(statuses)
    return rep


# ============================================================================ one-step TRAINING parity (review F08, 2026-09-14)
def _directed_fixture(n: int, dim: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.normalize(torch.randn(n, dim, generator=g), dim=-1)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and (i * 3 + j) % 5 in (0, 1)]      # asymmetric directed graph, some nodes without in-edges
    ei = torch.tensor(edges, dtype=torch.int64).t()
    return x, ei


def _grad_dict(m: torch.nn.Module):
    return {k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in m.named_parameters()}


def _max_diff(a: Dict[str, Optional[torch.Tensor]], b: Dict[str, Optional[torch.Tensor]]) -> Dict[str, Any]:
    out = {}
    for k in a:
        if a[k] is None and b.get(k) is None:
            continue
        if a[k] is None or b.get(k) is None:
            out[k] = "ONE_SIDE_NONE"; continue
        out[k] = float((a[k] - b[k]).abs().max())
    return out


def bg_one_step_training_parity(*, dim: int = 384, hidden: int = 1024, out: int = 512, n: int = 8, seed: int = 0, lr: float = 1e-3, wd: float = 2e-4,
                                tau: float = 0.3, k: int = 3, strength: float = 0.8, tol: float = TOL) -> Dict[str, Any]:
    """Fixed directed fixture, identical active weights and identical corruption draw: the port's training step (our driver
    objective: encode -> neg_all -> Adam(lr, wd), no clipping) against a fresh pinned GATSCL driven the way train_un1.py
    drives it (SCL branch: x + 0.8||x|| eps/||eps|| on min(3,N) actors, encode, neg_all, Adam.step). Compares the
    corruption formula, z, loss, every active gradient and the weights after ONE Adam step; also reports the known
    difference for a two-graph batch (native concatenates graphs so the global mean mixes MAS; we take the mean of
    per-graph losses)."""
    from mhguard.view_v2.models_v2 import blind_native_corruption
    x, ei = _directed_fixture(n, dim, seed)
    port = BlindGuardPatchedPort(dim=dim, hidden=hidden, out=out)
    fresh = load_pinned_blindguard_GATSCL()(in_channels=dim, hidden_channels=hidden, out_channels=out, type=0)
    fresh.load_state_dict(port.m.state_dict())
    # corruption: our function vs the train_un1 formula on the same random draws
    g1 = torch.Generator().manual_seed(seed + 1)
    xc_ours, idx = blind_native_corruption(x, g1, k=k, strength=strength)
    g2 = torch.Generator().manual_seed(seed + 1)
    idx_ref = torch.zeros(n, dtype=torch.long); idx_ref[torch.randperm(n, generator=g2)[:min(k, n)]] = 1
    noise = torch.nn.functional.normalize(torch.randn(x.shape, generator=g2), dim=1)
    xc_ref = x + noise * (strength * torch.norm(x, dim=1, keepdim=True)) * idx_ref.unsqueeze(1)
    corr_diff = float((xc_ours - xc_ref).abs().max()); idx_same = bool(torch.equal(idx, idx_ref))
    # one step, ours
    port.train(); opt_p = torch.optim.Adam(port.parameters(), lr=lr, weight_decay=wd)
    z_p = port(xc_ours, ei); loss_p = port.loss(z_p, idx, tau); opt_p.zero_grad(); loss_p.backward(); g_p = _grad_dict(port.m); opt_p.step()
    # one step, native reference
    fresh.train(); opt_f = torch.optim.Adam(fresh.parameters(), lr=lr, weight_decay=wd)
    z_f = fresh.encode(xc_ours, ei); loss_f = fresh.neg_all(z_f, idx, tem=tau); opt_f.zero_grad(); loss_f.backward(); g_f = _grad_dict(fresh); opt_f.step()   # same corrupted input on both sides; the formula is compared separately above
    gdiff = _max_diff(g_p, g_f)
    wdiff = {k_: float((port.m.state_dict()[k_] - fresh.state_dict()[k_]).abs().max()) for k_ in fresh.state_dict()}
    active = sorted(k_ for k_, g in g_f.items() if g is not None and float(g.abs().sum()) > 0)
    inactive = sorted(k_ for k_, g in g_f.items() if g is None or float(g.abs().sum()) == 0)
    # batch of two graphs: known difference
    x2, ei2 = _directed_fixture(n, dim, seed + 7)
    with torch.no_grad():
        port.eval(); fresh.eval()
        l_ours = 0.5 * (port.loss(port(x, ei), idx, tau) + port.loss(port(x2, ei2), idx, tau))
        xcat = torch.cat([x, x2]); eicat = torch.cat([ei, ei2 + n], dim=1); idxcat = torch.cat([idx, idx])
        l_native_batched = fresh.neg_all(fresh.encode(xcat, eicat), idxcat, tem=tau)
    worst = max([float((z_p - z_f).abs().max()), abs(float(loss_p) - float(loss_f))] + [v for v in gdiff.values() if isinstance(v, float)] + list(wdiff.values()))
    corr_ok = corr_diff <= 1e-6                                          # two evaluation orders of the same formula: float32 rounding only
    return {"fixture": {"n": n, "dim": dim, "hidden": hidden, "out": out, "edges": int(ei.shape[1]), "nodes_without_incoming": int((torch.bincount(ei[1], minlength=n) == 0).sum()), "seed": seed},
            "optimizer": {"kind": "Adam", "lr": lr, "weight_decay": wd, "clipping": None, "native_source": "train_un1.py: Adam(lr, wd) + CosineAnnealingLR(T_max 10, eta_min 1e-5); no clipping"},
            "corruption_formula_max_abs_diff": corr_diff, "corruption_index_identical": idx_same,
            "encoder_output_max_abs_diff": float((z_p - z_f).abs().max()), "loss": {"ours": float(loss_p), "native": float(loss_f), "abs_diff": abs(float(loss_p) - float(loss_f))},
            "gradient_max_abs_diff_by_parameter": gdiff, "weights_after_one_adam_step_max_abs_diff": wdiff,
            "active_parameters": active, "inactive_parameters_no_gradient": inactive,
            "loss_definition": "neg_all: SupCon over L2-normalised z with temperature tau; positives = same corruption label (self-pair included in the mask, as in the pinned code); denominator = exp(sim) + sum of negatives; mean over nodes",
            "known_difference_two_graph_batch": {"ours_mean_of_per_graph_losses": float(l_ours), "native_single_concatenated_graph": float(l_native_batched),
                                                 "note": "the pinned x_graph = x.mean(0) spans the whole batch, so native batching mixes MAS graphs; our driver keeps graphs separate by design (documented, not reproduced)"},
            "status": "PASS" if (worst <= tol and idx_same and corr_ok) else "FAIL", "tolerance": tol, "corruption_formula_tolerance": 1e-6,
            "claim": "ONE_STEP_TRAINING_PARITY_ON_FIXED_INPUT (paper-faithful MARBLE adaptation with documented code fixes; not a bitwise benchmark reproduction)"}


def gs_one_step_training_parity(*, dim: int = 384, hidden: int = 1024, heads: int = 8, layers: int = 2, n: int = 8, seed: int = 0, lr: float = 1e-3, wd: float = 2e-4,
                                dropout: float = 0.0, tol: float = TOL) -> Dict[str, Any]:
    """Identical MyGAT weights and identical (x, edge_index, edge_attr, y): our masked BCE step (full observable mask) against
    the pinned train.py step (BCEWithLogits over all nodes, Adam(lr, wd), no clipping); with a partial mask the
    normalisation difference is reported as a documented deviation. dropout 0 keeps the two forward passes deterministic."""
    from mhguard.view_v2.adapters import GSGraphInput
    from mhguard.view_v2.models_v2 import gs_loss, load_pinned_gsafeguard_MyGAT
    x, ei = _directed_fixture(n, dim, seed)
    g = torch.Generator().manual_seed(seed + 3)
    ea = torch.nn.functional.normalize(torch.randn(ei.shape[1], dim, generator=g), dim=-1)
    y = torch.zeros(n, dtype=torch.long); y[torch.randperm(n, generator=g)[:2]] = 1
    port = GSafeguardPaperPort(dim=dim, hidden=hidden, heads=heads, layers=layers, dropout=dropout)
    fresh = load_pinned_gsafeguard_MyGAT()(dim, hidden, out_channels=1, heads=heads, num_layers=layers, edge_dim=(1, dim), dropout=dropout)
    fresh.load_state_dict(port.gat.state_dict())
    full = torch.ones(n, dtype=torch.bool)
    port.train(); fresh.train()
    opt_p = torch.optim.Adam(port.parameters(), lr=lr, weight_decay=wd); opt_f = torch.optim.Adam(fresh.parameters(), lr=lr, weight_decay=wd)
    gi = GSGraphInput("fixture", "fixture", x, ei, ea, full, y)
    logits_p = port(gi); loss_p = gs_loss(logits_p, y, full); opt_p.zero_grad(); loss_p.backward(); g_p = _grad_dict(port.gat); opt_p.step()
    logits_f = fresh(x, ei, ea.unsqueeze(1)); loss_f = torch.nn.BCEWithLogitsLoss()(logits_f, y.float().unsqueeze(-1)); opt_f.zero_grad(); loss_f.backward(); g_f = _grad_dict(fresh); opt_f.step()
    gdiff = _max_diff(g_p, g_f)
    wdiff = {k_: float((port.gat.state_dict()[k_] - fresh.state_dict()[k_]).abs().max()) for k_ in fresh.state_dict()}
    partial = full.clone(); partial[:2] = False
    with torch.no_grad():
        port.eval(); lp = port(gi)
        masked = float(gs_loss(lp, y, partial)); unmasked = float(torch.nn.BCEWithLogitsLoss()(lp.unsqueeze(-1), y.float().unsqueeze(-1)))
    worst = max([float((logits_p - logits_f.squeeze(-1)).abs().max()), abs(float(loss_p) - float(loss_f))] + [v for v in gdiff.values() if isinstance(v, float)] + list(wdiff.values()))
    return {"fixture": {"n": n, "dim": dim, "hidden": hidden, "heads": heads, "layers": layers, "edges": int(ei.shape[1]), "positives": int(y.sum()), "seed": seed},
            "optimizer": {"kind": "Adam", "lr": lr, "weight_decay": wd, "clipping": None, "native_source": "train.py: BCEWithLogitsLoss -> backward -> Adam.step, no clipping"},
            "logits_max_abs_diff": float((logits_p - logits_f.squeeze(-1)).abs().max()), "loss": {"ours_full_mask": float(loss_p), "native": float(loss_f), "abs_diff": abs(float(loss_p) - float(loss_f))},
            "gradient_max_abs_diff_by_parameter": gdiff, "weights_after_one_adam_step_max_abs_diff": wdiff,
            "masked_bce_normalisation": {"ours_partial_mask_mean_over_observable": masked, "native_mean_over_all_nodes": unmasked,
                                         "note": "documented deviation: we average the BCE over observable nodes only; native averages over every node (it has no observability mask)"},
            "input_construction_note": "native train.py builds x by scatter_mean(edge_attr[:,0,:], edge_index[0]) and the validation path by edge_index[1] (endpoint mismatch in the public code); our adapter feeds each actor's own authored history and the realised sender->receiver histories (documented fix, not reproduced)",
            "status": "PASS" if worst <= tol else "FAIL", "tolerance": tol,
            "claim": "ONE_STEP_TRAINING_PARITY_ON_FIXED_INPUT (paper-faithful MARBLE adaptation with documented code fixes; not a bitwise benchmark reproduction)"}
