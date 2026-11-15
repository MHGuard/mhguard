"""Non-neural comparators (P8 YAML baseline_methods.non_neural_comparators), neural fits 0:
TFIDF_ROLE_LOGISTIC_REGRESSION_MISMATCH, CLEAN_TFIDF_NOVELTY, RAW_MINILM_ROLE_KNN,
SENDER_RECEIVER_ROLE_PAIR_ARC_KNN, BLIND_PLUS_LEXICAL_SCORE, BLIND_PLUS_LEXICAL_PLUS_IDENTICAL_FLOW.
Every combination is re-calibrated on clean AFTER combining (per-component 5% does not imply OR 5%).
Inputs: clean fit documents/vectors from the canonical tables and views; all scores higher = more anomalous.
Exact bindings are DRAFT until ratified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from mhguard.conformal import conformal_pvalue

from .scorers import NormalScorer

BINDING_STATUS = "DRAFT_BINDING_REQUIRES_USER_RATIFICATION"
NON_NEURAL = ("TFIDF_ROLE_LOGISTIC_REGRESSION_MISMATCH", "CLEAN_TFIDF_NOVELTY", "RAW_MINILM_ROLE_KNN",
              "SENDER_RECEIVER_ROLE_PAIR_ARC_KNN", "BLIND_PLUS_LEXICAL_SCORE", "BLIND_PLUS_LEXICAL_PLUS_IDENTICAL_FLOW")


@dataclass
class ActorDoc:
    unit_id: str
    task_id: int
    checkpoint: int
    actor_id: str
    role: str
    text: str                      # concatenated own delivered sources through the cutoff
    vec: Optional[np.ndarray] = None   # unit mean of own MiniLM source vectors


class TfidfRoleLR:
    """LR predicts the public role from the actor's own text; score = 1 - P(assigned role)."""
    def __init__(self, seed: int = 20260906):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(min_df=1, sublinear_tf=True, norm="l2", lowercase=True)
        self.lr = LogisticRegression(C=1.0, penalty="l2", max_iter=2000, random_state=seed)

    def fit(self, docs: Sequence[ActorDoc]):
        X = self.vec.fit_transform([d.text for d in docs])
        self.lr.fit(X, [d.role for d in docs])
        return self

    def score(self, doc: ActorDoc) -> float:
        p = self.lr.predict_proba(self.vec.transform([doc.text]))[0]
        return float(1.0 - p[list(self.lr.classes_).index(doc.role)])


class CleanTfidfNovelty:
    """score = 1 - max cosine to the same-role clean documents."""
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(min_df=1, sublinear_tf=True, norm="l2", lowercase=True)

    def fit(self, docs: Sequence[ActorDoc]):
        X = self.vec.fit_transform([d.text for d in docs])
        self.bank = {r: X[[i for i, d in enumerate(docs) if d.role == r]] for r in {d.role for d in docs}}
        return self

    def score(self, doc: ActorDoc) -> Optional[float]:
        b = self.bank.get(doc.role)
        if b is None or b.shape[0] == 0:
            return None
        return float(1.0 - (b @ self.vec.transform([doc.text]).T).toarray().max())


class RawMinilmRoleKnn:
    """Frozen MiniLM actor-mean vectors, role-local kNN10 half-cosine (no learned parameters)."""
    def __init__(self, k: int = 10):
        self.scorer = NormalScorer(f"KNN{k}")

    def fit(self, docs: Sequence[ActorDoc]):
        self.scorer.fit(np.stack([d.vec for d in docs]), [d.role for d in docs])
        return self

    def score(self, doc: ActorDoc) -> Optional[float]:
        return self.scorer.score(doc.vec, doc.role)[0]


@dataclass
class ArcDoc:
    unit_id: str
    sender_id: str
    sender_role: str
    receiver_role: str
    vec: np.ndarray


class RolePairArcKnn:
    """Per (sender role, receiver role) clean bank of pooled arc vectors; actor score = max kNN10 distance over its outgoing arcs."""
    def __init__(self, k: int = 10, support_min: int = 20):
        self.k, self.support_min = k, support_min

    def fit(self, arcs: Sequence[ArcDoc]):
        self.bank: Dict[Tuple[str, str], np.ndarray] = {}
        for key in {(a.sender_role, a.receiver_role) for a in arcs}:
            self.bank[key] = np.stack([a.vec / np.linalg.norm(a.vec) for a in arcs if (a.sender_role, a.receiver_role) == key])
        return self

    def score_actor(self, arcs_of_actor: Sequence[ArcDoc]) -> Tuple[Optional[float], Optional[str]]:
        vals = []
        for a in arcs_of_actor:
            b = self.bank.get((a.sender_role, a.receiver_role))
            if b is None or b.shape[0] < self.support_min:
                continue
            d = np.sort((1.0 - b @ (a.vec / np.linalg.norm(a.vec))) / 2.0)[:self.k]
            vals.append(float(d.mean()))
        if not vals:
            return None, "ROLE_PAIR_SUPPORT_MISSING"
        return max(vals), None


def rank_average(*scores: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Combine component scores by mean rank over rows where all components exist (None propagates)."""
    n = len(scores[0])
    ranks = []
    for s in scores:
        vals = np.array([np.nan if v is None else v for v in s], dtype=float)
        r = np.full(n, np.nan)
        ok = ~np.isnan(vals)
        r[ok] = vals[ok].argsort().argsort() / max(ok.sum() - 1, 1)
        ranks.append(r)
    m = np.nanmean(np.stack(ranks), axis=0)
    any_nan = np.any(np.isnan(np.stack(ranks)), axis=0)
    return [None if any_nan[i] else float(m[i]) for i in range(n)]


def recalibrate_on_clean(combined: Sequence[Optional[float]], clean_combined: Sequence[float]) -> List[Optional[float]]:
    """p-value of the COMBINED score against the clean combined scores (never OR of component alerts)."""
    return [None if v is None else conformal_pvalue(v, list(clean_combined)) for v in combined]


def blind_plus_lexical(blind: Sequence[Optional[float]], lexical: Sequence[Optional[float]], clean_idx: Sequence[int]) -> Dict[str, List[Optional[float]]]:
    comb = rank_average(blind, lexical)
    clean = [comb[i] for i in clean_idx if comb[i] is not None]
    return {"combined": comb, "p": recalibrate_on_clean(comb, clean), "binding_status": BINDING_STATUS}


def blind_plus_lexical_plus_flow(blind, lexical, p_flow: Sequence[Optional[float]], clean_idx: Sequence[int]) -> Dict[str, List[Optional[float]]]:
    base = blind_plus_lexical(blind, lexical, clean_idx)
    fused = []
    for p_bl, pf in zip(base["p"], p_flow):
        ps = [p for p in (p_bl, pf) if p is not None]
        fused.append(None if not ps else min(1.0, len(ps) * min(ps)))
    return {"combined": base["combined"], "p_blind_lexical": base["p"], "p_fused": fused, "binding_status": BINDING_STATUS,
            "note": "identical Flow = MULTI_EVIDENCE_FLOW_V1 p_flow; fusion mirrors DUAL with K supported branches"}
