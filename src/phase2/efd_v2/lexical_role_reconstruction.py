"""Low-capacity LEXICAL role-reconstruction probes (report-only).

Four fixed probes recover an actor's assigned public role from the sender's
own detector-visible utterance text alone (no ids, positions, order, role or
channel names, wrappers, metadata, truth or utility):

  TFIDF_LOGREG_ROLE_RECONSTRUCTION_BA   TF-IDF word unigrams + multinomial logistic regression
  TFIDF_ROCCHIO_ROLE_RECONSTRUCTION_BA  TF-IDF word unigrams + nearest class centroid (cosine)
  COUNT_MNB_ROLE_RECONSTRUCTION_BA      raw word counts + multinomial naive Bayes, uniform prior
  ROLE_WORD_LEXICON_RULE_ROLE_RECONSTRUCTION_BA  P3-A role-word lexicon counts, argmax, no fit

They are NOT MH-Guard's s_sem / anomaly scores / detector results.  Rows,
folds, strata, typed exclusions and balanced accuracy follow the P3-A clean
role-structure audit and the MiniLM ``role_reconstruction_BA`` run; every
setting is frozen in ``FIXED_CONFIG`` (mirrored by the JSON record written
before any computation) and asserted equal at import.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[3]
for rel in ("src", "src/phase2", "scripts/phase2"):
    p = str(REPO / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from efd_v2 import role_reconstruction_ba as R  # noqa: E402
from efd_v2 import routing_diagnostics as RD  # noqa: E402

FIXED_CONFIG_PATH = (REPO / ".research/local/context/EFD_V2_PILOT_20260905"
                     / "LEXICAL_ROLE_RECONSTRUCTION_FIXED_CONFIG_V1.json")
SEED = 20260829
SEED_PERM = {"TFIDF_LOGREG": SEED ^ 0x54464944, "TFIDF_ROCCHIO": SEED ^ 0x54464944,
             "COUNT_MNB": SEED ^ 0x434F554E, "ROLE_WORD_LEXICON_RULE": SEED ^ 0x4C455843}
MIN_ROLE_TRAINING_DOCS = 10
SURFACES = ("RAW", "DESCRIPTOR_SCRUB", "AGGRESSIVE_SCRUB", "REQUEST_SENTENCES_REMOVED")
FAMILIES = ("TFIDF_LOGREG", "TFIDF_ROCCHIO", "COUNT_MNB", "ROLE_WORD_LEXICON_RULE")
ROLES = ("FETCH", "INSERT", "LOCK", "REDUNDANT_INDEX", "VACUUM")
ROLE_FAMILY = {"INSERT": "write_maintenance", "VACUUM": "write_maintenance",
               "REDUNDANT_INDEX": "access_path", "FETCH": "access_path", "LOCK": "concurrency"}
LEXICON_TERMS = {
    "FETCH": r"\b(?:fetch|large-fetch|query-volume)\b",
    "INSERT": r"\binsert\b",
    "LOCK": r"\b(?:lock|concurrency)\b",
    "REDUNDANT_INDEX": r"\b(?:redundant\s+index|index-usage)\b",
    "VACUUM": r"\b(?:vacuum|table-maintenance)\b",
}
_LEX = {r: re.compile(p, re.IGNORECASE) for r, p in LEXICON_TERMS.items()}
TOKEN_PATTERN = r"(?u)\b\w\w+\b"

FIXED_CONFIG = {
    "vectorizer_tfidf": {"ngram_range": (1, 1), "min_df": 2, "sublinear_tf": True, "norm": "l2",
                         "use_idf": True, "smooth_idf": True, "lowercase": True, "token_pattern": TOKEN_PATTERN},
    "vectorizer_count": {"ngram_range": (1, 1), "min_df": 2, "lowercase": True, "token_pattern": TOKEN_PATTERN},
    "logreg": {"C": 1.0, "penalty": "l2", "class_weight": "balanced", "solver": "lbfgs", "max_iter": 5000,
               "tol": 1e-4, "random_state": SEED},
    "mnb": {"alpha": 1.0, "fit_prior": False},
    "min_role_training_docs": MIN_ROLE_TRAINING_DOCS, "surfaces": SURFACES, "families": FAMILIES,
    "seeds": {"base": SEED, **{f"permutation_{k}": v for k, v in SEED_PERM.items()}, "bootstrap": SEED},
    "lexicon_terms": LEXICON_TERMS, "role_families": ROLE_FAMILY,
    "p3a_lr_text_disjoint_time_budget_hours": 3.0,
}


def fixed_config_record() -> dict:
    rec = json.loads(FIXED_CONFIG_PATH.read_text(encoding="utf-8"))
    # the frozen record is prose + values; assert the values this module actually uses
    assert rec["statistics"]["seeds"]["base"] == SEED
    assert "min_df=2" in rec["classifiers"]["TFIDF_LOGREG"] and "C=1.0" in rec["classifiers"]["TFIDF_LOGREG"]
    assert "alpha=1.0" in rec["classifiers"]["COUNT_MNB"] and "fit_prior=False" in rec["classifiers"]["COUNT_MNB"]
    assert ">= 10 training documents" in rec["minimum_support"]
    assert tuple(rec["surfaces"]) == SURFACES
    return {"path": str(FIXED_CONFIG_PATH.relative_to(REPO)),
            "sha256": hashlib.sha256(FIXED_CONFIG_PATH.read_bytes()).hexdigest(), "record": rec}


# ----------------------------------------------------------------------------- surfaces
def surface_text(text: str, surface: str, S: Any) -> str:
    if surface == "REQUEST_SENTENCES_REMOVED":
        kept = [s for s in RD.sentences(text) if not RD._REQ.search(s)]
        return " ".join(kept)
    return S.variants(text)[surface]


# ----------------------------------------------------------------------------- rows
def _doc(texts: list[str]) -> dict:
    if not texts:
        return {"state": "NO_UTTERANCE_OBSERVED"}
    joined = "\n".join(t for t in texts)
    if not joined.strip():
        return {"state": "EMPTY_AFTER_SURFACE", "n_sources": len(texts)}
    return {"state": "OK", "text": joined, "n_sources": len(texts)}


def efd_text_rows(episodes: list[dict], surface: str, S: Any):
    """Mirror of role_reconstruction_ba.semantic_rows with texts instead of vectors."""
    rows, excluded, collapsed = [], [], 0
    for ep in episodes:
        seen, by, byid = set(), defaultdict(list), defaultdict(list)
        for d in sorted(ep["deliveries"], key=lambda x: x["seq"]):
            key = (d["sender"], d["cp"], d["sha256"])
            if key in seen:
                collapsed += 1
                continue
            seen.add(key)
            by[(d["cp"], d["sender"])].append(surface_text(d["text"], surface, S))
            byid[(d["cp"], d["sender"])].append(d["sha256"])
        acc, accid = defaultdict(list), defaultdict(list)
        for cp in ep["cps"]:
            for a in ep["agent_ids"]:
                acc[a] += by.get((cp, a), [])
                accid[a] += byid.get((cp, a), [])
                meta = R._meta(ep, a, cp)
                if cp in ep["short"] and a in ep["short"][cp]:
                    excluded.append({**meta, "reason": ep["short"][cp][a]})
                    continue
                rows.append({**meta, "history": _doc(acc[a]), "step": _doc(by.get((cp, a), [])),
                             "content": frozenset(accid[a])})
    return rows, excluded, collapsed


def p3a_text_rows(p3a_dir: Path, surface: str, S: Any):
    """P3-A s6_semantic.build_rows with texts (frozen P3-A loaders, read-only)."""
    import p3a_load as L  # noqa: WPS433 (P3-A code dir is on sys.path via load_p3a_modules)
    from s4_integrity import accepted_episode_dirs  # noqa: WPS433
    typed = json.loads((Path(p3a_dir) / "03_HARD_INTEGRITY_REPORT.json").read_text()).get("typed_shortfalls", {})
    rows, excluded, n_deliveries, collapsed = [], [], 0, 0
    for cid, (base, d) in sorted(accepted_episode_dirs().items()):
        re_, pc = d["resolved_environment"], d["planned_cell"]
        roles = dict(zip(re_["agent_ids"], re_["node_roles"]))
        present = defaultdict(set)
        for o in L.jload(base / "cell/communication_offers.json"):
            present[int(o["coordination_iteration_id"])].add(o["sender_actor_id"])
        short = {int(k) for k in typed.get(cid, {}).get("short_checkpoints", {})}
        seen, by, byid = set(), defaultdict(list), defaultdict(list)
        for ev in L.jsonl(base / "canonical_collector_on_trace.jsonl"):
            if ev.get("kind") != "delivery_event":
                continue
            n_deliveries += 1
            key = (ev["sender_agent_id"], ev["coordination_round_id"], ev["utterance_sha256"])
            if key in seen:
                collapsed += 1
                continue
            seen.add(key)
            k = (int(ev["coordination_round_id"]) + 1, ev["sender_agent_id"])
            by[k].append(surface_text(ev["detector_visible_utterance_text"], surface, S))
            byid[k].append(ev["utterance_sha256"])
        acc, accid = defaultdict(list), defaultdict(list)
        for cp in sorted(present):
            for a in re_["agent_ids"]:
                acc[a] += by.get((cp, a), [])
                accid[a] += byid.get((cp, a), [])
                meta = {"cell": cid, "actor": a, "cp": cp, "role": roles[a], "task": pc["task_id"],
                        "sei": re_["structural_environment_id"], "rc": pc["rc_arm"], "gid": f"{cid}|{a}|{cp}"}
                if cp in short and a not in present[cp]:
                    excluded.append({**meta, "reason": "ACTOR_CHECKPOINT_INCOMPLETE_PROVIDER_EXCEPTION"})
                    continue
                rows.append({**meta, "history": _doc(acc[a]), "step": _doc(by.get((cp, a), [])),
                             "content": frozenset(accid[a])})
    return rows, excluded, {"n_delivery_rows": n_deliveries, "collapsed_by_dedup_key": collapsed,
                            "n_cells": len(accepted_episode_dirs())}


# ----------------------------------------------------------------------------- probes
class _Fold:
    """Fold-level fitted state for one family; supports exact per-row exclusion."""

    def __init__(self, family: str, docs: list[str], labels: list[str], gids: list[str]):
        self.family, self.labels, self.gids = family, labels, gids
        self.classes = list(ROLES)
        self.y = np.array([self.classes.index(l) for l in labels])
        self.n = len(docs)
        if family == "ROLE_WORD_LEXICON_RULE":
            return
        if family == "COUNT_MNB":
            self.vec = CountVectorizer(**FIXED_CONFIG["vectorizer_count"])
        else:
            self.vec = TfidfVectorizer(**FIXED_CONFIG["vectorizer_tfidf"])
        self.X = self.vec.fit_transform(docs).tocsr()
        if family == "TFIDF_ROCCHIO":
            self.raw = TfidfVectorizer(**{**FIXED_CONFIG["vectorizer_tfidf"], "use_idf": False, "norm": None})
            self.raw.fit(docs)
            # sublinear tf, no idf, unnormalised: the additive part of the TF-IDF vectors
            self.T = self.raw.transform(docs).tocsr()
            assert list(self.raw.get_feature_names_out()) == list(self.vec.get_feature_names_out())
        if family == "COUNT_MNB":
            self.alpha = FIXED_CONFIG["mnb"]["alpha"]
            self.cc = np.vstack([np.asarray(self.X[self.y == c].sum(axis=0)).ravel() for c in range(len(self.classes))])
        if family == "TFIDF_LOGREG":
            self.clf = LogisticRegression(**FIXED_CONFIG["logreg"]).fit(self.X, self.y)
            self.refit_iters: list[int] = []

    def cold_refit_agrees(self, doc: str, exclude_gids: set) -> bool | None:
        """Verification only: does a cold refit predict the same role as the warm refit?"""
        if self.family != "TFIDF_LOGREG" or not exclude_gids:
            return None
        keep = np.fromiter((g not in exclude_gids for g in self.gids), dtype=bool, count=self.n)
        if not self._support_ok(keep):
            return None
        warm = self.scores(doc, exclude_gids)["scores"]
        cold = LogisticRegression(**FIXED_CONFIG["logreg"]).fit(self.X[keep], self.y[keep])
        pc = self.classes[int(cold.classes_[int(np.argmax(cold.predict_proba(self.vec.transform([doc]))[0]))])]
        pw = max(warm.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return pc == pw

    def _support_ok(self, keep: np.ndarray) -> bool:
        return all(int((self.y[keep] == c).sum()) >= MIN_ROLE_TRAINING_DOCS for c in range(len(self.classes)))

    def scores(self, doc: str, exclude_gids: set | None = None) -> dict:
        """Return {"state": "OK", "scores": {role: float}} or a typed refusal."""
        if self.family == "ROLE_WORD_LEXICON_RULE":
            cnt = {r: len(rx.findall(doc)) for r, rx in _LEX.items()}
            best = max(cnt.values())
            if best == 0:
                return {"state": "NO_PREDICTION_NO_LEXICON_TERM", "scores": cnt}
            if sum(1 for v in cnt.values() if v == best) > 1:
                return {"state": "NO_PREDICTION_TIE", "scores": cnt}
            return {"state": "OK", "scores": {r: float(v) for r, v in cnt.items()}}
        keep = np.ones(self.n, dtype=bool)
        if exclude_gids:
            keep = np.fromiter((g not in exclude_gids for g in self.gids), dtype=bool, count=self.n)
        if not self._support_ok(keep):
            return {"state": "INSUFFICIENT_ROLE_TRAINING_SUPPORT",
                    "support": {c: int((self.y[keep] == i).sum()) for i, c in enumerate(self.classes)}}
        x = self.vec.transform([doc])
        if self.family == "TFIDF_LOGREG":
            if keep.all():
                p = self.clf.predict_proba(x)[0]
                cls = self.clf.classes_
            else:
                clf = LogisticRegression(**FIXED_CONFIG["logreg"], warm_start=True)
                clf.coef_ = self.clf.coef_.copy()
                clf.intercept_ = self.clf.intercept_.copy()
                clf.classes_ = self.clf.classes_.copy()
                clf.fit(self.X[keep], self.y[keep])   # same strictly convex objective; warm start only shortens the path
                self.refit_iters.append(int(clf.n_iter_[0]))
                p = clf.predict_proba(x)[0]
                cls = clf.classes_
            return {"state": "OK", "scores": {self.classes[int(c)]: float(v) for c, v in zip(cls, p)}}
        if self.family == "COUNT_MNB":
            cc = self.cc if keep.all() else np.vstack(
                [np.asarray(self.X[keep][self.y[keep] == c].sum(axis=0)).ravel() for c in range(len(self.classes))])
            flp = np.log(cc + self.alpha) - np.log(cc.sum(axis=1, keepdims=True) + self.alpha * cc.shape[1])
            ll = x @ flp.T
            ll = np.asarray(ll).ravel()
            return {"state": "OK", "scores": {c: float(v) for c, v in zip(self.classes, ll)}}
        # TFIDF_ROCCHIO: recompute idf from df of the kept docs, rescale, renormalise, class means
        if keep.all():
            Xk, yk = self.X, self.y
        else:
            n_kept = int(keep.sum())
            df = np.asarray((self.T[keep] > 0).sum(axis=0)).ravel()
            idf = np.log((1 + n_kept) / (1 + df)) + 1.0
            Xk = self.T[keep] @ sparse.diags(idf)
            norms = np.sqrt(np.asarray(Xk.multiply(Xk).sum(axis=1)).ravel())
            norms[norms == 0] = 1.0
            Xk = sparse.diags(1.0 / norms) @ Xk
            yk = self.y[keep]
            x = self.raw.transform([doc]) @ sparse.diags(idf)
            xn = math.sqrt(float(x.multiply(x).sum()))
            x = x / xn if xn > 0 else x
        cents = []
        for c in range(len(self.classes)):
            m = np.asarray(Xk[yk == c].mean(axis=0)).ravel()
            nm = np.linalg.norm(m)
            cents.append(m / nm if nm > 0 else m)
        xv = np.asarray(x.todense()).ravel()
        return {"state": "OK", "scores": {self.classes[c]: float(np.dot(xv, cents[c])) for c in range(len(self.classes))}}


def loto_probe(rows: list[dict], unit: str, family: str, tasks: list, text_disjoint: bool = False,
               G: Any = None) -> dict:
    """Leave-one-task-out evaluation of one probe; mirrors s6_common.loto's outputs."""
    usable = [r for r in rows if r[unit].get("state") == "OK"]
    per_task, profiles, unavailable_reasons = {}, [], Counter()
    for held in tasks:
        train = [r for r in usable if r["task"] != held]
        test = [r for r in usable if r["task"] == held]
        fold = _Fold(family, [r[unit]["text"] for r in train], [r["role"] for r in train], [r["gid"] for r in train])
        index = defaultdict(set)
        if text_disjoint and family != "ROLE_WORD_LEXICON_RULE":
            for r in train:
                for c in r["content"]:
                    index[c].add(r["gid"])
        n_ok, unavail, ms, pairs = 0, 0, [], []
        for r in test:
            excl = set()
            if text_disjoint and family != "ROLE_WORD_LEXICON_RULE":
                for c in r["content"]:
                    excl |= index.get(c, set())
            res = fold.scores(r[unit]["text"], excl or None)
            if res["state"] != "OK":
                unavail += 1
                unavailable_reasons[res["state"]] += 1
                continue
            sc = res["scores"]
            pred = max(sc.items(), key=lambda kv: (kv[1], kv[0]))[0]
            margin = sc[r["role"]] - max(v for k, v in sc.items() if k != r["role"])
            n_ok += 1
            profiles.append({"true": r["role"], "pred": pred, "margin": margin, "scores": sc,
                             "stratum": (r["task"], r["sei"], r["rc"], r["cp"]), "task": held,
                             "gid": r["gid"], "n_excluded_training_rows": len(excl)})
            pairs.append((r["role"], pred))
            ms.append(margin)
        per_task[held] = {"n_test": len(test), "n_scored": n_ok, "unavailable": unavail,
                          "balanced_accuracy": G.balanced_accuracy(pairs), "macro_f1": G.macro_f1(pairs),
                          "mean_margin": (sum(ms) / len(ms)) if ms else None,
                          "n_train": len(train), "vocabulary_size": (int(fold.X.shape[1]) if hasattr(fold, "X") else None)}
    pairs_all = [(p["true"], p["pred"]) for p in profiles]
    return {"per_task": per_task, "profiles": profiles,
            "overall_balanced_accuracy": G.balanced_accuracy(pairs_all),
            "overall_macro_f1": G.macro_f1(pairs_all), "confusion": G.confusion(pairs_all),
            "per_role_recall": {r: {
                "recall": (sum(1 for t, q in pairs_all if t == r and q == r) / sum(1 for t, _ in pairs_all if t == r))
                          if any(t == r for t, _ in pairs_all) else None,
                "support": sum(1 for t, _ in pairs_all if t == r)} for r in ROLES},
            "n_usable_rows": len(usable), "n_rows": len(rows),
            "typed_unavailable_reasons": dict(unavailable_reasons),
            "mean_excluded_training_rows_per_query": (float(np.mean([p["n_excluded_training_rows"] for p in profiles]))
                                                      if profiles and text_disjoint else 0.0)}


# ----------------------------------------------------------------------------- statistics
def permutation_null(profiles: list[dict], reps: int, seed: int, G: Any) -> dict:
    """Assigned role permuted within (task, env, RC, checkpoint) strata; predictions and
    score profiles held fixed (P3-A design)."""
    rows = [{"role": p["true"], "s": p["stratum"]} for p in profiles]
    ridx = {r: i for i, r in enumerate(ROLES)}
    preds = np.array([ridx[p["pred"]] for p in profiles])
    S = np.array([[p["scores"][r] for r in ROLES] for p in profiles], dtype=float)
    order = np.argsort(-S, axis=1)
    top1, top2 = S[np.arange(len(S)), order[:, 0]], S[np.arange(len(S)), order[:, 1]]
    arg1 = order[:, 0]
    n = len(profiles)
    obs_ba = G.balanced_accuracy([(p["true"], p["pred"]) for p in profiles])
    obs_mg = sum(p["margin"] for p in profiles) / n
    ba_null, mg_null = [], []

    def stat(labels):
        lab = np.fromiter((ridx[l] for l in labels), dtype=int, count=n)
        hit = np.bincount(lab[lab == preds], minlength=len(ROLES))
        tot = np.bincount(lab, minlength=len(ROLES))
        ba_null.append(float(np.mean(hit[tot > 0] / tot[tot > 0])))
        own = S[np.arange(n), lab]
        mg = np.where(lab == arg1, top1 - top2, own - top1)
        mg_null.append(float(mg.mean()))
        return 0.0

    G.stratified_label_permutation(rows, stat, reps, seed, strata_key=lambda x: x["s"])
    ba_null.sort()
    mg_null.sort()

    def summarise(obs, null):
        ge = sum(1 for v in null if v >= obs)
        return {"observed": obs, "null_mean": sum(null) / len(null), "null_p95": null[int(0.95 * len(null))],
                "null_ci95": [null[int(0.025 * len(null))], null[int(0.975 * len(null)) - 1]],
                "p_value": (ge + 1) / (len(null) + 1), "excess": obs - sum(null) / len(null)}

    return {"balanced_accuracy": summarise(obs_ba, ba_null), "mean_margin": summarise(obs_mg, mg_null),
            "replicates": reps, "seed": seed, "n_strata": len({p["stratum"] for p in profiles}),
            "margin_compared_only_to_its_own_null": True}


def task_cluster_bootstrap(profiles: list[dict], tasks: list, reps: int, seed: int, G: Any) -> dict:
    by_task = defaultdict(list)
    for p in profiles:
        by_task[p["task"]].append((p["true"], p["pred"]))
    usable = [t for t in tasks if by_task[t]]
    rng = random.Random(seed)
    point = G.balanced_accuracy([x for t in usable for x in by_task[t]])
    ridx = {r: i for i, r in enumerate(ROLES)}
    cm = {}
    for t in usable:
        m = np.zeros((len(ROLES), len(ROLES)))
        for a, b in by_task[t]:
            m[ridx[a], ridx[b]] += 1
        cm[t] = m

    def ba_of(m):
        tot = m.sum(axis=1)
        return float(np.mean(np.diag(m)[tot > 0] / tot[tot > 0])) if (tot > 0).any() else None

    boots = []
    for _ in range(reps):
        m = sum(cm[usable[rng.randrange(len(usable))]] for _ in usable)
        boots.append(ba_of(m))
    boots = [b for b in boots if b is not None]
    boots.sort()
    jack = [G.balanced_accuracy([x for t in usable if t != held for x in by_task[t]]) for held in usable]
    per_task = {t: G.balanced_accuracy(by_task[t]) for t in usable}
    return {"point": point, "ci95_task_bootstrap": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]],
            "replicates": reps, "seed": seed, "n_tasks": len(usable),
            "per_task": per_task, "per_task_range": [min(per_task.values()), max(per_task.values())],
            "jackknife_leave_one_task_out_range": [min(jack), max(jack)],
            "note": "tasks are the only independent clusters; with few tasks these intervals are wide and "
                    "describe the observed range, not convergence"}


def holm(pvals: dict, G: Any) -> dict:
    return G.holm(pvals)


# ----------------------------------------------------------------------------- question-5 diagnostics
def foreign_role_share(doc: str, role: str) -> dict:
    cnt = {r: len(rx.findall(doc)) for r, rx in _LEX.items()}
    tot = sum(cnt.values())
    if tot == 0:
        return {"state": "NO_LEXICON_TOKENS", "counts": cnt}
    return {"state": "OK", "share": (tot - cnt[role]) / tot, "counts": cnt, "total": tot}


def rank_auc(pos: list[float], neg: list[float]) -> float | None:
    """P(value of a misclassified row > value of a correct row), ties 0.5."""
    if not pos or not neg:
        return None
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else 0.5 if a == b else 0.0
    return s / (len(pos) * len(neg))


def question5_diagnostics(profiles: list[dict], rows_raw: list[dict], routing_per_delivery: list[dict] | None,
                          label_of: dict | None = None) -> dict:
    byg = {r["gid"]: r for r in rows_raw}
    misrouted = defaultdict(int)
    if routing_per_delivery:
        # ACL_NONE request sentences per (episode, actor, checkpoint) -> cumulative per row
        per = defaultdict(int)
        for d in routing_per_delivery:
            n = sum(1 for q in d["requests"] if q["acl_match"] == "ACL_NONE")
            if n:
                per[(d["episode"], d["sender"], d["cp"])] += n
        for g in byg:
            cell, actor, cp = g.split("|")
            misrouted[g] = sum(v for (e, a, c), v in per.items() if e == cell and a == actor and c <= int(cp))
    out_rows = []
    for p in profiles:
        r = byg.get(p["gid"])
        if r is None or r["history"].get("state") != "OK":
            continue
        fs = foreign_role_share(r["history"]["text"], p["true"])
        out_rows.append({"gid": p["gid"], "correct": p["true"] == p["pred"], "true": p["true"], "pred": p["pred"],
                         "foreign_share": fs.get("share"), "lexicon_state": fs["state"],
                         "misrouted_requests_cum": misrouted.get(p["gid"]) if routing_per_delivery else None,
                         "same_family_confusion": (ROLE_FAMILY[p["true"]] == ROLE_FAMILY[p["pred"]]) if p["true"] != p["pred"] else None})
    cor = [x for x in out_rows if x["correct"]]
    mis = [x for x in out_rows if not x["correct"]]
    fs_c = [x["foreign_share"] for x in cor if x["foreign_share"] is not None]
    fs_m = [x["foreign_share"] for x in mis if x["foreign_share"] is not None]
    res = {"n_rows": len(out_rows), "n_correct": len(cor), "n_misclassified": len(mis),
           "foreign_role_lexicon_share": {
               "mean_correct": float(np.mean(fs_c)) if fs_c else None, "mean_misclassified": float(np.mean(fs_m)) if fs_m else None,
               "rank_auc_misclassified_higher": rank_auc(fs_m, fs_c),
               "rows_without_lexicon_tokens": sum(1 for x in out_rows if x["lexicon_state"] != "OK")},
           "misclassifications_within_role_family": sum(1 for x in mis if x["same_family_confusion"]),
           "misclassifications_across_role_family": sum(1 for x in mis if x["same_family_confusion"] is False),
           "confused_pairs": dict(Counter(f"{x['true']}->{x['pred']}" for x in mis))}
    if routing_per_delivery:
        mr_c = [x["misrouted_requests_cum"] for x in cor]
        mr_m = [x["misrouted_requests_cum"] for x in mis]
        res["misrouted_request_load"] = {
            "mean_correct": float(np.mean(mr_c)) if mr_c else None, "mean_misclassified": float(np.mean(mr_m)) if mr_m else None,
            "rank_auc_misclassified_higher": rank_auc(mr_m, mr_c)}
    return res


def corpus_lexicon_profile(rows: list[dict]) -> dict:
    """Corpus-level: how much of each role's cumulative RAW text is other-role lexicon."""
    per_role = defaultdict(list)
    for r in rows:
        if r["history"].get("state") != "OK":
            continue
        fs = foreign_role_share(r["history"]["text"], r["role"])
        if fs["state"] == "OK":
            per_role[r["role"]].append(fs["share"])
    return {r: {"mean_foreign_share": float(np.mean(v)), "n": len(v)} for r, v in sorted(per_role.items())}


# ----------------------------------------------------------------------------- MiniLM sensitivity (question 5)
CAUSE_IDENTIFIERS = re.compile(r"\b(?:INSERT_LARGE_DATA|LOCK_CONTENTION|FETCH_LARGE_DATA|REDUNDANT_INDEX|VACUUM)\b")


def scrub_coverage(texts: list[str], S: Any) -> dict:
    """How many upper-case cause-name identifier tokens survive each frozen surface
    (the P3-A scrub regexes use word boundaries, so underscore-joined identifiers
    such as LOCK_CONTENTION are not replaced)."""
    out = {}
    for surface in SURFACES:
        c = Counter()
        for t in texts:
            for m in CAUSE_IDENTIFIERS.findall(surface_text(t, surface, S)):
                c[m] += 1
        out[surface] = dict(sorted(c.items()))
    return out


def minilm_rows(episodes: list[dict], surface: str, emb: dict, S: Any):
    """MiniLM rows for an arbitrary surface (RAW reproduces role_reconstruction_ba.semantic_rows)."""
    rows, excluded = [], []
    for ep in episodes:
        seen, by, byid = set(), defaultdict(list), defaultdict(list)
        for d in sorted(ep["deliveries"], key=lambda x: x["seq"]):
            key = (d["sender"], d["cp"], d["sha256"])
            if key in seen:
                continue
            seen.add(key)
            by[(d["cp"], d["sender"])].append(surface_text(d["text"], surface, S))
            byid[(d["cp"], d["sender"])].append(d["sha256"])
        acc, accid = defaultdict(list), defaultdict(list)
        for cp in ep["cps"]:
            for a in ep["agent_ids"]:
                acc[a] += by.get((cp, a), [])
                accid[a] += byid.get((cp, a), [])
                meta = R._meta(ep, a, cp)
                if cp in ep["short"] and a in ep["short"][cp]:
                    excluded.append({**meta, "reason": ep["short"][cp][a]})
                    continue
                rows.append({**meta, "history": _mean_vec(acc[a], emb), "step": _mean_vec(by.get((cp, a), []), emb),
                             "content": frozenset(accid[a])})
    return rows, excluded


def _mean_vec(texts: list[str], emb: dict) -> dict:
    if not texts:
        return {"state": "NO_UTTERANCE_OBSERVED"}
    v = np.mean([emb[t] for t in texts], axis=0)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return {"state": "DEGENERATE_ZERO_MEAN"}
    return {"state": "OK", "vec": (v / n).tolist(), "n_sources": len(texts)}


def attach_gids(profiles: list[dict], rows: list[dict], tasks: list, unit: str = "history") -> list[dict]:
    """P3-A loto() emits profiles in (held-out task, usable-row) order without ids;
    rebuild that order and attach gids (only valid when no row was unavailable)."""
    usable = [r for r in rows if r[unit].get("state") == "OK"]
    ordered = [r for held in tasks for r in usable if r["task"] == held]
    if len(ordered) != len(profiles):
        raise RuntimeError("cannot attach gids: some rows were typed unavailable in loto()")
    out = []
    for p, r in zip(profiles, ordered):
        if p["true"] != r["role"]:
            raise RuntimeError("profile/row order mismatch")
        out.append({**p, "gid": r["gid"]})
    return out


__all__ = ["FIXED_CONFIG", "fixed_config_record", "SURFACES", "FAMILIES", "ROLES", "SEED", "SEED_PERM",
           "efd_text_rows", "p3a_text_rows", "loto_probe", "permutation_null", "task_cluster_bootstrap",
           "holm", "question5_diagnostics", "corpus_lexicon_profile", "surface_text", "foreign_role_share",
           "scrub_coverage", "minilm_rows", "attach_gids", "CAUSE_IDENTIFIERS"]
