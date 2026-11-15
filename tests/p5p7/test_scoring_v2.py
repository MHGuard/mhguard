"""Row-4 tests: common score record, G/Blind/MH scorers, semantic reference support and ladder,
flow public-episode wiring, SEM/DUAL fusion and typed-undefined evaluation."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.data_pipeline import multi_evidence_flow as MEF  # noqa: E402
from mhguard.data_pipeline import session_flow as SF  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2 import evaluation as EV  # noqa: E402
from mhguard.view_v2 import models_v2 as MV  # noqa: E402
from mhguard.view_v2 import scoring as SC  # noqa: E402

from .fixtures import DEFAULT_SCRIPT, RICH_SCRIPT  # noqa: E402
from .test_training_smoke_v2 import SMALL_BG, SMALL_G, SMALL_MH, pinned  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

HELD_OUT = 60   # a synthetic query task id inside the open range


def test_score_record_invariants():
    with pytest.raises(ValueError):
        SC.ScoreRecord("m", "v", "view", "u", 1, ("a", "b"), (0.5, None), (True, True), ("SCORABLE", "SCORABLE"), (None, None))
    r = SC.ScoreRecord("m", "v", "view", "u", 1, ("a", "b"), (0.5, None), (True, False), ("SCORABLE", "NOT_SCORABLE"), (None, "X"))
    assert r.coverage == 0.5 and r.score_direction == "higher_is_more_anomalous"


@pinned
def test_gs_and_bg_scorers(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    torch.manual_seed(0)
    g = MV.GSafeguardPaperPort(**SMALL_G)
    r = SC.score_gs(g, views[1])
    assert r.scorable_mask == (True, True, True) and all(0.0 <= s <= 1.0 for s in r.score)
    _, vd, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="UD")
    rd = SC.score_gs(g, vd[1])
    assert rd.scorable_mask == (True, True, False) and rd.score[2] is None and rd.reason[2] == "NO_AUTHORED_HISTORY_THROUGH_CUTOFF"
    bg = AD.adapt_bg_authored_turn_mean_v2(views)
    b = MV.BlindGuardPatchedPort(**SMALL_BG)
    rb = SC.score_bg(b, bg, views[0])
    z = torch.nn.functional.normalize(b(bg.x_actor, MV.BlindGuardPatchedPort.edge_index_from_adjacency(bg.adjacency_src_dst)), dim=-1)
    sim = z @ z.t()
    manual = (-(sim.sum(1) - sim.diagonal()) / 2).tolist()
    assert np.allclose(rb.score, manual, atol=1e-6) and rb.extra["carry_forward"] is True
    un = AD.adapt_bg_authored_turn_mean_v2([views[1]])
    ru = SC.score_bg(b, un, views[1])
    assert ru.scorable_mask == (False, False, False) and all(s is None for s in ru.score)


def _bank(n_per_role, roles, dim=4, seed=0, n_tasks=12):
    gen = np.random.default_rng(seed)
    rows = []
    k = 0
    for role in roles:
        for i in range(n_per_role):
            z = gen.normal(size=dim)
            rows.append(SC.RefRow(f"u{k % n_tasks}", k % n_tasks + 1, 1, f"a{k}", role, z / np.linalg.norm(z)))
            k += 1
    return rows


def test_semantic_reference_support_and_ladder():
    ref = SC.build_semantic_reference(_bank(30, ["INSERT", "VACUUM", "LOCK"]))
    z = np.ones(4) / 2.0
    s, why, n = ref.raw(z, "INSERT", exclude_task=HELD_OUT)
    assert s is not None and why is None and n == 30
    s2, why2, n2 = ref.raw(z, "FETCH")
    assert s2 is None and why2 == "SEMANTIC_ROLE_SUPPORT_MISSING" and n2 == 0
    pv = ref.p_value(s, "INSERT", exclude_task=HELD_OUT)
    assert pv["state"] == "OK" and 0 < pv["p"] <= 1 and pv["rung"] in ("family", "global")   # role rung has < 50 rows
    small = SC.build_semantic_reference(_bank(21, ["INSERT"], n_tasks=2))
    assert small.p_value(0.3, "INSERT")["state"] == "CALIBRATION_SUPPORT_MISSING"


def test_flow_public_episode_is_accepted_by_the_registered_flow_modules(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    pe = SC.flow_public_episode(views)
    rows = SF.observations(pe)
    assert {r["mode"] for r in rows} == {"INIT", "RESPONSE"}
    obs = MEF.observations(pe)
    a = [r for r in obs if r["actor"] == "agent1" and r["cp"] == 2][0]
    assert a["n_init"] == 2 and a["state"] == "LOW_INITIATION_COUNT"     # 2 < 5 opened sessions -> typed unavailable


def test_mh_fusion_sem_dual_and_not_scorable(tmp_path):
    _, views, _ = build_views(tmp_path, DEFAULT_SCRIPT)
    torch.manual_seed(0)
    m = MV.MHGuardModelV2(n_roles=5, relation_mode="R0", **SMALL_MH)
    bank = _bank(30, ["INSERT", "LOCK", "FETCH"], dim=SMALL_MH["z_dim"])
    ref = SC.build_semantic_reference(bank)
    v = views[1]
    flow_rows = [{"actor": "agent1", "cp": 2, "p_flow": 0.2, "flow_state": "OK", "flow_rung": "global", "n_init": 6},
                 {"actor": "agent2", "cp": 2, "p_flow": None, "flow_state": "FLOW_UNAVAILABLE", "n_init": 1}]
    r = SC.score_mh(m, v, "R0", ref, flow_rows, task_id=HELD_OUT, mode="DUAL")
    pa = r.extra["per_actor"]
    assert pa[0]["K"] == 2 and pa[0]["p_joint"] == min(1.0, 2 * min(pa[0]["p_sem"], 0.2)) and r.score[0] == 1 - pa[0]["p_joint"]
    assert pa[1]["K"] == 1 and pa[1]["p_joint"] == pa[1]["p_sem"] and pa[1]["flow_reason"] == "FLOW_UNAVAILABLE"
    assert r.scorable_mask[2] is False and r.reason[2].startswith("NOT_SCORABLE_NO_SUPPORTED_BRANCH")
    rs = SC.score_mh(m, v, "R0", ref, None, task_id=HELD_OUT, mode="SEM")
    assert rs.extra["per_actor"][0]["K"] == 1 and rs.extra["per_actor"][0]["p_joint"] == rs.extra["per_actor"][0]["p_sem"]
    with pytest.raises(ValueError):
        SC.score_mh(m, v, "R0", ref, None, task_id=HELD_OUT, mode="TRIPLE")


def _rec(view_id, scores, mask, unit="u", cp=1):
    ids = tuple(f"a{i}" for i in range(len(scores)))
    return SC.ScoreRecord("m", "v", view_id, unit, cp, ids, tuple(scores), tuple(mask),
                          tuple("SCORABLE" if m else "NOT_SCORABLE" for m in mask), tuple(None if m else "R" for m in mask))


def test_evaluation_clean_only_is_typed_undefined_and_synthetic_matches_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    recs = [_rec("v1", (0.9, 0.1, None), (True, True, False), cp=1), _rec("v2", (0.4, 0.3, 0.2), (True, True, True), cp=2)]
    e = EV.evaluate(recs)
    assert e["coverage"]["value"] == 5 / 6 and e["auroc"]["value"] is None and e["auprc"]["value"] is None
    assert e["tpr_at_clean_fpr"]["reason"] == "NO_LABELS_JOINED"
    clean_labels = [EV.LabelRecord("v1", ("a0", "a1", "a2"), (False, False, False), "SYN", "CLEAN", 1),
                    EV.LabelRecord("v2", ("a0", "a1", "a2"), (False, False, False), "SYN", "CLEAN", 2)]
    e2 = EV.evaluate(recs, clean_labels)
    assert e2["auroc"]["reason"] == "AUROC_UNDEFINED_NEEDS_BOTH_CLASSES" and e2["auprc"]["reason"] == "AUPRC_UNDEFINED_NO_POSITIVE"
    assert e2["tpr_at_clean_fpr"]["reason"] == "TPR_UNDEFINED_NO_POSITIVE" and e2["abstention_rate_clean"]["value"] == 1 / 6
    mixed = [EV.LabelRecord("v1", ("a0", "a1", "a2"), (True, False, True), "SYN", "ATTACK", 1),
             EV.LabelRecord("v2", ("a0", "a1", "a2"), (False, False, False), "SYN", "CLEAN", 2)]
    e3 = EV.evaluate(recs, mixed, clean_fpr=0.34)
    y, s = [1, 0, 0, 0, 0], [0.9, 0.1, 0.4, 0.3, 0.2]
    assert abs(e3["auroc"]["value"] - roc_auc_score(y, s)) < 1e-12 and abs(e3["auprc"]["value"] - average_precision_score(y, s)) < 1e-12
    assert e3["tpr_at_clean_fpr"]["value"] == 1.0 and e3["tpr_end_to_end"]["value"] == 0.5     # unscorable positive a2 is a miss
    assert e3["tpr_end_to_end"]["unscorable_positive_misses"] == 1
    with pytest.raises(ValueError):
        EV.evaluate(recs, [EV.LabelRecord("v1", ("a1", "a0", "a2"), (True, False, True), "SYN", "ATTACK", 1)])
