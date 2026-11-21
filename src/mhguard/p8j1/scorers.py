# Paper map (MH-Guard): Section 4.3, Eq. (7) -- role-pattern scorer (role mean, shared shrinkage covariance, Mahalanobis distance / d).
"""The nine registered normal-reference scorers (P8 formula §7). Fitted on the D_fit reference bank only
(eval-mode z, role provenance stored, never fed to the network); role support >= 20; a role without
support is typed unsupported. All raw scores: higher = more anomalous.
KNN5/10/20 mean half-cosine to the k nearest same-role bank rows; CENTROID_UNIT_MEAN half-cosine to the
unit role mean; SPHERICAL_PROTOTYPE_2/3/4 Lloyd (cosine assignment, L2 centroid update, fixed seed, 5
restarts, 100 iterations, tol 1e-6), half-cosine to the nearest prototype; DIAGONAL_MAHALANOBIS with
var = .9 role var + .1 pooled residual var + 1e-5, divided by the dimension; ROLE_MEAN_SHARED_SHRINKAGE_
COVARIANCE = Ledoit-Wolf on role-mean residuals, Mahalanobis divided by the dimension (not in [0,1])."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROLE_SUPPORT_MIN = 20
SCORER_IDS = ("KNN5", "KNN10", "KNN20", "CENTROID_UNIT_MEAN", "SPHERICAL_PROTOTYPE_2", "SPHERICAL_PROTOTYPE_3", "SPHERICAL_PROTOTYPE_4",
              "DIAGONAL_MAHALANOBIS", "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE")


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def _half_cos(z: np.ndarray, bank: np.ndarray) -> np.ndarray:
    return (1.0 - bank @ z) / 2.0


def spherical_lloyd(x: np.ndarray, k: int, seed: int = 0, restarts: int = 5, iters: int = 100, tol: float = 1e-6) -> np.ndarray:
    x = _unit(x)
    best, best_obj = None, -np.inf
    for r in range(restarts):
        rng = np.random.default_rng(seed + r)
        c = x[rng.choice(x.shape[0], size=min(k, x.shape[0]), replace=False)]
        prev = None
        for _ in range(iters):
            assign = np.argmax(x @ c.T, axis=1)
            new = np.stack([_unit(x[assign == j].mean(axis=0)) if np.any(assign == j) else c[j] for j in range(c.shape[0])])
            obj = float(np.sum(np.max(x @ new.T, axis=1)))
            c = new
            if prev is not None and abs(obj - prev) < tol:
                break
            prev = obj
        if obj > best_obj:
            best, best_obj = c, obj
    return best


@dataclass
class NormalScorer:
    scorer_id: str
    role_support_min: int = ROLE_SUPPORT_MIN
    state: Dict[str, Dict] = field(default_factory=dict)
    shared: Dict[str, np.ndarray] = field(default_factory=dict)
    dim: int = 0

    def fit(self, bank_z: np.ndarray, roles: Sequence[str], seed: int = 0) -> "NormalScorer":
        if self.scorer_id not in SCORER_IDS:
            raise ValueError(self.scorer_id)
        z = _unit(np.asarray(bank_z, dtype=np.float64))
        roles = np.asarray(roles)
        self.dim = z.shape[1]
        self.state = {}
        residuals = []
        for r in sorted(set(roles.tolist())):
            zr = z[roles == r]
            st = {"n": int(zr.shape[0]), "supported": zr.shape[0] >= self.role_support_min}
            if not st["supported"]:
                self.state[r] = st
                continue
            mu = zr.mean(axis=0)
            st["mu"], st["mu_unit"] = mu, _unit(mu)
            if self.scorer_id.startswith("KNN"):
                st["bank"] = zr
            elif self.scorer_id.startswith("SPHERICAL_PROTOTYPE_"):
                st["prototypes"] = spherical_lloyd(zr, int(self.scorer_id.rsplit("_", 1)[1]), seed=seed)
            elif self.scorer_id == "DIAGONAL_MAHALANOBIS":
                st["var_role"] = zr.var(axis=0)
            residuals.append(zr - mu)
            self.state[r] = st
        if residuals:
            res = np.concatenate(residuals)
            if self.scorer_id == "DIAGONAL_MAHALANOBIS":
                pooled = res.var(axis=0)
                for st in self.state.values():
                    if st.get("supported"):
                        st["var"] = 0.9 * st["var_role"] + 0.1 * pooled + 1e-5
            elif self.scorer_id == "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE":
                from sklearn.covariance import LedoitWolf
                lw = LedoitWolf().fit(res)
                self.shared["precision"] = np.linalg.pinv(lw.covariance_)
                self.shared["shrinkage"] = float(lw.shrinkage_)
        return self

    def score(self, z: np.ndarray, role: str) -> Tuple[Optional[float], Optional[str]]:
        st = self.state.get(role)
        if st is None or not st.get("supported"):
            return None, "SEMANTIC_ROLE_SUPPORT_MISSING"
        z = _unit(np.asarray(z, dtype=np.float64))
        sid = self.scorer_id
        if sid.startswith("KNN"):
            k = int(sid[3:])
            d = np.sort(_half_cos(z, st["bank"]))[:k]
            return float(d.mean()), None
        if sid == "CENTROID_UNIT_MEAN":
            return float((1.0 - st["mu_unit"] @ z) / 2.0), None
        if sid.startswith("SPHERICAL_PROTOTYPE_"):
            return float(np.min(_half_cos(z, st["prototypes"]))), None
        if sid == "DIAGONAL_MAHALANOBIS":
            return float(np.mean((z - st["mu"]) ** 2 / st["var"])), None
        d = z - st["mu"]
        return float(d @ self.shared["precision"] @ d / self.dim), None

    def support(self) -> Dict[str, Dict]:
        return {r: {"n": st["n"], "supported": st["supported"]} for r, st in self.state.items()}


def fit_all_scorers(bank_z: np.ndarray, roles: Sequence[str], seed: int = 0, role_support_min: int = ROLE_SUPPORT_MIN) -> Dict[str, NormalScorer]:
    """``role_support_min`` below the registered 20 is an ENGINEERING override and must be recorded by the caller."""
    return {sid: NormalScorer(sid, role_support_min=role_support_min).fit(bank_z, roles, seed) for sid in SCORER_IDS}
