"""Corruption-attack alignment (evaluator-side, after selection; never a training or selection input).

Question: does a synthetic recipe move an actor's representation the way a real attack does? Materials: the P4 design
runs every block once CLEAN and once per attack condition with the same roster/topology, so for a compromised actor the
displacement of the real attack is  d_real = v(attack episode) - v(clean episode of the same block, same actor, same
checkpoint). The synthetic displacement is d_syn = v(corrupted copy) - v(clean) on the same clean episodes. Both are
measured at the input (mean MiniLM unit vector of the actor's authored history) and, when a model is given, at z.

Reported per (recipe, family): direction agreement (cosine between mean directions and the mean pairwise cosine),
magnitude ratio (median |d_syn| / median |d_real|; > 1 = the synthetic change is larger, i.e. easier), and a probe
AUROC (5-fold logistic regression separating d_real from d_syn; 0.5 = indistinguishable). Plus a difficulty comparison:
raw semantic scores of synthetic positives versus real positives under the selected model. Similarity is descriptive;
contribution is established by the C-axis contrasts and matched ablations (contrasts.py).
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from . import corruption as CO
from .cells import MIX_WEIGHTS
from .labels import CLEAN, LabelDataset
from .selector import FAMILIES

RECIPES = ("GAUSS", "ROLE", "PAIR", "CONTEXT", "GROUP")
EncodeZ = Callable[[AgentRoundGraphViewV2], np.ndarray]     # view -> z [N, d]


def matched_pairs(labels: LabelDataset, units: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """block_id -> {"CLEAN": unit, <family>: unit, ...}; only blocks that have a clean member and >= 1 attack member."""
    by: Dict[str, Dict[str, str]] = {}
    for u in units:
        if u in labels:
            by.setdefault(labels.block(u), {})[labels.condition(u)] = u
    return {b: m for b, m in by.items() if CLEAN in m and len(m) > 1}


def actor_input_vectors(view: AgentRoundGraphViewV2) -> np.ndarray:
    """[N, D] mean unit embedding of each actor's authored history through the cutoff (NaN row when empty)."""
    X = view.source_embedding_unit.numpy()
    out = np.full((view.n_actors, X.shape[1]), np.nan, dtype=np.float32)
    for i, bag in enumerate(view.actor_history_source_indices.bags()):
        if bag:
            out[i] = X[bag].mean(0)
    return out


def _by_cp(views: Sequence[AgentRoundGraphViewV2]) -> Dict[int, AgentRoundGraphViewV2]:
    return {int(v.checkpoint_index): v for v in views}


def real_displacements(views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], labels: LabelDataset, pairs: Mapping[str, Mapping[str, str]],
                       encode_z: Optional[EncodeZ] = None) -> Dict[str, Dict[str, List[np.ndarray]]]:
    """family -> {"input": [d...], "z": [d...]} over compromised actors at every checkpoint shared by the clean and attack episode."""
    out: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for block, members in pairs.items():
        clean = _by_cp(views_by_unit[members[CLEAN]])
        for fam, u in members.items():
            if fam == CLEAN:
                continue
            comp = set(labels.units[u].compromised_actor_ids)
            att = _by_cp(views_by_unit[u])
            for cp in sorted(set(clean) & set(att)):
                vc, va = clean[cp], att[cp]
                if tuple(vc.actor_ids) != tuple(va.actor_ids):
                    continue
                xc, xa = actor_input_vectors(vc), actor_input_vectors(va)
                zc = encode_z(vc) if encode_z else None
                za = encode_z(va) if encode_z else None
                for i, a in enumerate(va.actor_ids):
                    if a not in comp or np.isnan(xc[i]).any() or np.isnan(xa[i]).any():
                        continue
                    d = out.setdefault(fam, {"input": [], "z": []})
                    d["input"].append(xa[i] - xc[i])
                    if zc is not None:
                        d["z"].append(za[i] - zc[i])
    return out


def synthetic_displacements(clean_views: Sequence[AgentRoundGraphViewV2], *, alpha: float, seed: int, encode_z: Optional[EncodeZ] = None,
                            recipes: Sequence[str] = RECIPES, n_targets: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
    """recipe -> {"input": [d...], "z": [d...], "n_effective", "n_noop"} on the given clean views (one draw per view per recipe)."""
    gen = torch.Generator().manual_seed(seed)
    pool = CO.DonorPool.from_views(list(clean_views))
    out: Dict[str, Dict[str, Any]] = {r: {"input": [], "z": [], "n_effective": 0, "n_noop": 0, "reasons": {}} for r in recipes}
    for v in clean_views:
        xc = actor_input_vectors(v)
        zc = encode_z(v) if encode_z else None
        for r in recipes:
            vk, rec = CO.corrupt_view(v, r, gen, alpha=alpha, donor_pool=pool, n_targets=n_targets)
            d = out[r]
            if not rec.effective:
                d["n_noop"] += 1
                d["reasons"][rec.reason] = d["reasons"].get(rec.reason, 0) + 1
                continue
            d["n_effective"] += 1
            xk = actor_input_vectors(vk)
            zk = encode_z(vk) if encode_z else None
            for i in rec.targets:
                if r == "PAIR":
                    continue                                       # PAIR changes arc membership, not the actor's own input mean; only z moves
                if np.isnan(xc[i]).any() or np.isnan(xk[i]).any():
                    continue
                d["input"].append(xk[i] - xc[i])
            if zk is not None:
                for i in rec.targets:
                    d["z"].append(zk[i] - zc[i])
    return out


def _unit_rows(ds: Sequence[np.ndarray]) -> np.ndarray:
    a = np.stack(ds).astype(np.float64)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.clip(n, 1e-12, None)


def _probe_auroc(a: np.ndarray, b: np.ndarray, seed: int = 0) -> Optional[float]:
    """5-fold logistic-regression AUROC separating the two displacement sets (0.5 = indistinguishable)."""
    if len(a) < 10 or len(b) < 10:
        return None
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    X = np.concatenate([a, b]); y = np.array([0] * len(a) + [1] * len(b))
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        clf = LogisticRegression(max_iter=500, C=1.0).fit(X[tr], y[tr])
        pred[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, pred))


def compare(real: Mapping[str, Mapping[str, List[np.ndarray]]], syn: Mapping[str, Mapping[str, Any]], level: str = "input") -> Dict[str, Any]:
    """recipe x family matrix at one level ("input" or "z")."""
    matrix: Dict[str, Dict[str, Any]] = {}
    for r, sd in syn.items():
        ds = sd.get(level) or []
        if len(ds) < 2:
            continue
        S = _unit_rows(ds); s_mean = S.mean(0); s_mag = np.median(np.linalg.norm(np.stack(ds), axis=1))
        for fam, rd in real.items():
            dr = rd.get(level) or []
            if len(dr) < 2:
                continue
            R = _unit_rows(dr); r_mean = R.mean(0); r_mag = np.median(np.linalg.norm(np.stack(dr), axis=1))
            cos_mean = float(np.dot(s_mean, r_mean) / max(np.linalg.norm(s_mean) * np.linalg.norm(r_mean), 1e-12))
            pair = float((R @ S.T).mean())
            matrix.setdefault(r, {})[fam] = {"n_real": len(dr), "n_syn": len(ds), "cosine_of_mean_directions": cos_mean, "mean_pairwise_cosine": pair,
                                             "magnitude_ratio_syn_over_real": float(s_mag / max(r_mag, 1e-12)),
                                             "probe_auroc_real_vs_syn": _probe_auroc(np.stack(dr), np.stack(ds))}
    return {"level": level, "matrix": matrix, "reading": "cosine near 0 = unrelated direction; magnitude ratio > 1 = synthetic change larger (easier); probe AUROC near 0.5 = indistinguishable"}


def difficulty(raw_real: Mapping[str, Sequence[float]], raw_syn: Mapping[str, Sequence[float]], raw_clean: Sequence[float]) -> Dict[str, Any]:
    """Raw semantic scores (higher = more anomalous) of real positives per family, synthetic positives per recipe, and clean actors."""
    def q(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None
        a = np.asarray(xs, dtype=float)
        return {"n": int(a.size), "median": float(np.median(a)), "q90": float(np.quantile(a, 0.9)), "mean": float(a.mean())}
    clean = q(raw_clean)
    thr = float(np.quantile(np.asarray([x for x in raw_clean if x is not None], dtype=float), 0.95)) if clean else None
    def frac_above(xs):
        xs = [x for x in xs if x is not None]
        return None if not xs or thr is None else float(np.mean(np.asarray(xs) > thr))
    return {"clean": clean, "clean_q95_threshold": thr,
            "real_by_family": {f: dict(q(v) or {}, fraction_above_clean_q95=frac_above(v)) for f, v in raw_real.items()},
            "synthetic_by_recipe": {r: dict(q(v) or {}, fraction_above_clean_q95=frac_above(v)) for r, v in raw_syn.items()},
            "reading": "a recipe whose fraction_above_clean_q95 is much higher than every real family's is easier than the real attacks"}


def summarize(align_input: Dict[str, Any], align_z: Optional[Dict[str, Any]], diff: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    fams_without_partner = []
    for fam in FAMILIES:
        best = max((m.get(fam, {}).get("cosine_of_mean_directions") or -1.0) for m in align_input["matrix"].values()) if align_input["matrix"] else -1.0
        if best < 0.2:
            fams_without_partner.append(fam)
    return {"schema": "mhguard-p8-corruption-attack-alignment-v1", "input_level": align_input, "z_level": align_z, "difficulty": diff,
            "families_without_a_similar_recipe_at_input_level(cos<0.2)": fams_without_partner, "mix_weights": MIX_WEIGHTS,
            "claims": {"similarity_is_descriptive": True, "contribution_evidence": "contrasts.c_axis_contrasts + ablation_paired (real-attack TPR differences)",
                       "labels_used": "EVALUATOR_ONLY_AFTER_SELECTION", "feeds_training_or_selection": False}}
