"""Ablation transforms, neural baseline families and non-neural comparators."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.p8j1 import ablations as AB  # noqa: E402
from mhguard.p8j1 import baselines as BL  # noqa: E402
from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import corruption as CO  # noqa: E402
from mhguard.p8j1 import losses as LO  # noqa: E402
from mhguard.p8j1 import model as MO  # noqa: E402
from mhguard.p8j1 import nonneural as NN  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402

from .fixtures import RICH_SCRIPT, SWAP_SCRIPT, T  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402


def test_eight_ablations_transform_the_anchor():
    cfg = CE.cell_from_id("P8J1_R1_SET_MIX_L2_GATE", h=16, z=8)
    abl = AB.ablation_set(cfg)
    assert set(abl) == set(AB.ABLATIONS) and len(abl) == 8
    assert abl["R1_TO_R0"].relation == "R0" and abl["SET_TO_MEAN"].pooling == "MEAN" and abl["MIX_TO_GAUSS"].corruption == "GAUSS"
    w = abl["PAIR_REMOVED_RENORMALIZED"].recipe_weights()
    assert "PAIR" not in w and abs(sum(w.values()) - 1.0) < 1e-9 and abs(w["GAUSS"] - 0.25 / 0.75) < 1e-9
    assert abl["RANKING_TERM_REMOVED"].rank_weight == 0.0 and abl["GEOMETRY_TERM_REMOVED"].geometry_weight == 0.0
    assert "out" not in abl["OUTGOING_READOUT_REMOVED"].readouts and abl["GATE_TO_CONCAT"].fusion == "CONCAT"
    assert all(a.ablation_of.startswith(cfg.candidate_id + "|ABL:") for a in abl.values())
    for a in abl.values():                      # every ablation instantiates and runs
        MO.MHGuardP8J1(a, dim=8).eval()
    with pytest.raises(ValueError):
        AB.apply_ablation(cfg, "NOT_REGISTERED")


def test_neural_baseline_families_forward_and_backward(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    inp = AD.adapt_mh_v2(views[1], "R0")
    ego = BL.EgoOnlyMLP(dim=8, h=16, z=8)
    out = ego(inp)
    assert out.z.shape == (3, 8) and out.view_mask[:, 1:].sum() == 0          # no arc / global view
    typed = BL.TypedArcMLP(dim=8, h=16, z=8)
    o2 = typed(inp)
    assert o2.z.shape == (3, 8) and torch.isfinite(o2.z).all() and typed.mlp[0].in_features == 16 * 11
    gen = torch.Generator().manual_seed(0)
    vc, rec = CO.corrupt_view(views[1], "GAUSS", gen, alpha=0.3, n_targets=1)
    cfg = CE.CellConfig("R0", "MEAN", "GAUSS", "L0", "CONCAT", h=16, z=8)
    items = [LO.BatchItem(typed(inp), typed(AD.adapt_mh_v2(vc, "R0")), rec, inp.actor_role_index),
             LO.BatchItem(typed(AD.adapt_mh_v2(views[0], "R0")), typed(AD.adapt_mh_v2(vc, "R0")), rec, inp.actor_role_index)]
    loss, rep = LO.p8j1_loss(cfg, items, tau=0.1)
    loss.backward()
    assert torch.isfinite(loss) and typed.phi.weight.grad is not None
    bg = AD.adapt_bg_authored_turn_mean_v2(views)
    rab = BL.RoleAwareBlindExtension(dim=8, out=8, n_roles=5)
    z = rab.encode(bg.x_actor, bg.adjacency_src_dst, views[0].actor_public_role_index)
    l = rab.loss(z, torch.tensor([1, 0, 0]))
    l.backward()
    assert z.shape == (3, 8) and torch.isfinite(l) and rab.role.weight.grad is not None
    assert sum(p.fits for p in BL.baseline_plan().values()) == 70              # 12 search + 2 expansion per family (user 2026-09-14)


def test_non_neural_comparators():
    roles = ["INSERT", "LOCK", "FETCH"]
    rng = np.random.default_rng(0)
    docs = []
    for i in range(60):
        r = roles[i % 3]
        txt = {"INSERT": "insert rows table volume batch", "LOCK": "lock wait blocking session", "FETCH": "fetch rows scan query"}[r] + f" x{i % 7}"
        v = rng.normal(size=6) + (np.eye(6)[i % 3] * 3)
        docs.append(NN.ActorDoc("u", 1, 1, f"a{i}", r, txt, v / np.linalg.norm(v)))
    lr = NN.TfidfRoleLR().fit(docs)
    ok = NN.ActorDoc("q", 2, 1, "q", "LOCK", "lock wait blocking", None)
    bad = NN.ActorDoc("q", 2, 1, "q", "LOCK", "insert rows table volume", None)
    assert lr.score(ok) < lr.score(bad)
    nov = NN.CleanTfidfNovelty().fit(docs)
    assert nov.score(ok) < nov.score(bad) and nov.score(NN.ActorDoc("q", 2, 1, "q", "VACUUM", "vacuum", None)) is None
    knn = NN.RawMinilmRoleKnn().fit(docs)
    near = np.eye(6)[1] * 3 + rng.normal(size=6) * 0.1
    far = -np.eye(6)[1] * 3
    assert knn.score(NN.ActorDoc("q", 2, 1, "q", "LOCK", "", near / np.linalg.norm(near))) < knn.score(NN.ActorDoc("q", 2, 1, "q", "LOCK", "", far / np.linalg.norm(far)))
    arcs = [NN.ArcDoc("u", f"a{i}", "INSERT", "LOCK", rng.normal(size=4) + np.array([3, 0, 0, 0])) for i in range(25)]
    rp = NN.RolePairArcKnn().fit(arcs)
    s_ok, _ = rp.score_actor([NN.ArcDoc("q", "q", "INSERT", "LOCK", np.array([3.0, 0.1, 0, 0]))])
    s_far, _ = rp.score_actor([NN.ArcDoc("q", "q", "INSERT", "LOCK", np.array([-3.0, 0, 0, 0]))])
    s_none, why = rp.score_actor([NN.ArcDoc("q", "q", "INSERT", "FETCH", np.array([1.0, 0, 0, 0]))])
    assert s_ok < s_far and s_none is None and why == "ROLE_PAIR_SUPPORT_MISSING"
    comb = NN.blind_plus_lexical([0.1, 0.9, None, 0.5], [0.2, 0.8, 0.3, 0.4], clean_idx=[0, 3])
    assert comb["combined"][2] is None and comb["p"][2] is None and 0 < comb["p"][1] <= 1
    fused = NN.blind_plus_lexical_plus_flow([0.1, 0.9], [0.2, 0.8], [None, 0.01], clean_idx=[0])
    assert fused["p_fused"][1] == min(1.0, 2 * min(fused["p_blind_lexical"][1], 0.01))
