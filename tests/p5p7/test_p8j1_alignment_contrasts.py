"""Contribution tables (C-axis contrasts, ablation pairs) and the corruption-attack alignment analysis (2026-09-14)."""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.p8j1 import alignment as AL  # noqa: E402
from mhguard.p8j1 import contrasts as CT  # noqa: E402
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1.selector import FAMILIES  # noqa: E402

from .fixtures import A, B, Cc, RICH_SCRIPT  # noqa: E402
from .test_p8j1_pipeline import _unit  # noqa: E402

FAM = "SELECTIVE_INFORMATION_DISTORTION_V1"


def _row(cid, tpr, scorer="KNN10", mode="SEM", pid="NP01", fpr=0.03):
    return {"candidate_id": cid, "architecture_id": cid, "numeric_portfolio_id": pid, "scorer_id": scorer, "scoring_mode": mode, "tpr": dict(zip(FAMILIES, tpr)),
            "clean_role_macro_fpr": fpr, "replicate_ids": [0, 1], "namespace": "P8J1"}


def test_c_axis_contrasts_and_ablation_pairs():
    rows = []
    for c, tprs in (("GAUSS", [0.5, 0.5, 0.5, 0.5]), ("ROLE", [0.5, 0.7, 0.5, 0.5]), ("PAIR", [0.5, 0.5, 0.8, 0.5]), ("MIX", [0.55, 0.65, 0.75, 0.6])):
        rows.append(_row(f"P8J1_R1_SET_{c}_L2_GATE", tprs))
        rows.append(_row(f"P8J1_R0_MEAN_{c}_L0_CONCAT", [t - 0.1 for t in tprs]))
    rows.append(dict(_row("EGO_ONLY_MLP", [0.1] * 4), namespace="COMPARATOR"))
    ct = CT.c_axis_contrasts(rows)
    assert ct["n_pairs"] == 6 and all(p["C"] != "GAUSS" for p in ct["pairs"])
    pair = next(p for p in ct["pairs"] if p["C"] == "PAIR" and p["R"] == "R1")
    assert abs(pair["delta_tpr_vs_reference"][FAMILIES[2]] - 0.3) < 1e-9 and pair["delta_tpr_vs_reference"][FAMILIES[0]] == 0.0
    s = next(x for x in ct["summary"] if x["C"] == "ROLE")
    assert s["n_groups"] == 2 and s["positive_groups"][FAMILIES[1]] == 2 and abs(s["mean_delta_tpr"][FAMILIES[1]] - 0.2) < 1e-9
    parent = [_row("P8J1_R1_SET_MIX_L2_GATE", [0.6, 0.6, 0.8, 0.6])]
    abl = [_row("P8J1_R1_SET_MIX_L2_GATE|ABL:PAIR_REMOVED_RENORMALIZED", [0.6, 0.6, 0.5, 0.6]), _row("P8J1_R1_SET_MIX_L2_GATE|ABL:R1_TO_R0", [0.6, 0.4, 0.8, 0.6])]
    ap = CT.ablation_pairs(parent, abl)
    assert ap["n"] == 2 and abs(next(p for p in ap["pairs"] if p["ablation"] == "PAIR_REMOVED_RENORMALIZED")["delta_tpr_ablation_minus_parent"][FAMILIES[2]] + 0.3) < 1e-9
    assert all(p["delta_J"] < 0 for p in ap["pairs"])


def test_alignment_on_matched_fixture_pair(tmp_path):
    cdir, clean, task = _unit(tmp_path / "c", "ALN_C__task01", RICH_SCRIPT)
    # a fake "attack" member of the same block: actor A's embeddings shifted along a fixed direction
    rng = np.random.default_rng(0)
    direction = torch.tensor(rng.normal(size=8), dtype=torch.float32); direction = direction / direction.norm()
    attack = []
    ia = list(clean[0].actor_ids).index(A)
    for v in clean:
        rows = v.actor_history_source_indices.bags()[ia]
        unit = v.source_embedding_unit.clone(); raw = v.source_embedding_raw.clone()
        if rows:
            unit[rows] = torch.nn.functional.normalize(unit[rows] + 0.5 * direction, dim=-1); raw[rows] = unit[rows] * raw[rows].norm(dim=-1, keepdim=True)
        w = copy.copy(v); object.__setattr__(w, "source_embedding_unit", unit); object.__setattr__(w, "source_embedding_raw", raw); object.__setattr__(w, "unit_id", "ALN_A__task01")
        attack.append(w)
    lab = {"ALN_C__task01": LB.UnitLabels("ALN_C__task01", task, "blk", LB.CLEAN, None, None, None, None, tuple(clean[0].actor_ids), {a: False for a in clean[0].actor_ids}, (), None, "TEST_CLEAN", "x"),
           "ALN_A__task01": LB.UnitLabels("ALN_A__task01", task, "blk", FAM, FAM, "V", "persistent_self_profile_before_first_warmup", 1, tuple(clean[0].actor_ids),
                                          {A: True, B: False, Cc: False}, (A,), "s" * 64, "TEST_ATTACK", "x")}
    labels = LB.LabelDataset(lab)
    views = {"ALN_C__task01": clean, "ALN_A__task01": attack}
    pairs = AL.matched_pairs(labels, list(views))
    assert pairs == {"blk": {LB.CLEAN: "ALN_C__task01", FAM: "ALN_A__task01"}}
    enc = lambda v: AL.actor_input_vectors(v)                        # identity encoder for the z level
    real = AL.real_displacements(views, labels, pairs, enc)
    assert FAM in real and len(real[FAM]["input"]) >= 1 and len(real[FAM]["z"]) == len(real[FAM]["input"])
    syn = AL.synthetic_displacements(clean, alpha=0.3, seed=1, encode_z=enc)
    assert set(syn) == set(AL.RECIPES) and syn["GAUSS"]["n_effective"] >= 1
    cmp_in = AL.compare(real, syn, "input")
    assert "GAUSS" in cmp_in["matrix"] and FAM in cmp_in["matrix"]["GAUSS"]
    cell = cmp_in["matrix"]["GAUSS"][FAM]
    assert set(cell) == {"n_real", "n_syn", "cosine_of_mean_directions", "mean_pairwise_cosine", "magnitude_ratio_syn_over_real", "probe_auroc_real_vs_syn"}
    assert -1.0 <= cell["cosine_of_mean_directions"] <= 1.0 and cell["magnitude_ratio_syn_over_real"] > 0
    d = AL.difficulty({FAM: [0.9, 0.8]}, {"GAUSS": [0.95, 0.99, 0.97]}, [0.1] * 30 + [0.5])
    assert d["clean_q95_threshold"] is not None and d["synthetic_by_recipe"]["GAUSS"]["fraction_above_clean_q95"] == 1.0
    rep = AL.summarize(cmp_in, None, d)
    assert rep["claims"]["feeds_training_or_selection"] is False and isinstance(rep["families_without_a_similar_recipe_at_input_level(cos<0.2)"], list)


def test_flow_reference_policy_parity_between_evaluate_and_package(tmp_path):
    """The D_dev evaluator and the P8.6 package must fit the Flow reference on the same D_fit clean views (review B4)."""
    from mhguard.p8j1 import calibration as CA, ddev as DD
    from .fixtures import DEFAULT_SCRIPT
    _, v1, t1 = _unit(tmp_path / "1", "FLW_A__task01", DEFAULT_SCRIPT)
    _, v2, t2 = _unit(tmp_path / "2", "FLW_B__task02", RICH_SCRIPT)
    views = {"FLW_A__task01": v1, "FLW_B__task02": v2}; task_of = {"FLW_A__task01": t1, "FLW_B__task02": t2}
    try:
        a = DD.flow_reference_from_fit(views, task_of); b = CA.flow_reference(views, task_of)
    except Exception as exc:  # the two-unit fixture may be below the Flow reference support: both paths must then fail the same way
        with pytest.raises(type(exc)):
            CA.flow_reference(views, task_of)
        return
    assert a["reference_digest"] == b["manifest"]["reference_digest"] and a["source"] == "D_FIT_CLEAN_ONLY"
