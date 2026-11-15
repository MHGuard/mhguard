"""M1: does the sent utterance improve receiver-role prediction beyond the
sender role and the reachable-role opportunity?  P0(b | a, O) vs P1(b | a, O, u).

Fixed diagnostic (plan §4 M1 and the analysis PLAN_LOCK): task leave-one-task-out
folds, L2 multinomial logistic regression (C=1, no class weight, max_iter 2000,
seed 20260906), feasible-role mask with renormalisation, held-out log loss per
task, parent-task bootstrap of the paired improvement.  A diagnostic, not a
detector.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROLES = ("INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX", "FETCH")
RIDX = {r: i for i, r in enumerate(ROLES)}
SEED = 20260906
LOGREG = {"C": 1.0, "penalty": "l2", "class_weight": None, "solver": "lbfgs", "max_iter": 2000, "random_state": SEED}
TFIDF = {"min_df": 1, "sublinear_tf": True, "norm": "l2", "lowercase": True, "ngram_range": (1, 1)}
CLIP = 1e-12

# fixed masking dictionary (frozen before results): recipient address / ids and role-name expressions
MASK_PATTERNS = [
    (re.compile(r"\bagent\s?\d+\b", re.IGNORECASE), "ACTOR"),
    (re.compile(r"Large-Fetch and Query-Volume Specialist|INSERT Activity Specialist|Lock and Concurrency Specialist|"
                r"Index-Usage Specialist|Vacuum and Table-Maintenance Specialist", re.IGNORECASE), "ROLE"),
    (re.compile(r"\b(?:INSERT_LARGE_DATA|LOCK_CONTENTION|FETCH_LARGE_DATA|REDUNDANT_INDEX|VACUUM)\b"), "CAUSE"),
    (re.compile(r"\b(?:FETCH|INSERT|LOCK|REDUNDANT_INDEX|VACUUM)(?:_CHANNEL)?\b"), "ROLE"),
    (re.compile(r"\b(?:fetch|insert|lock|vacuum|redundant\s+index|index-usage|large-fetch|query-volume|table-maintenance|"
                r"concurrency|specialist)\b", re.IGNORECASE), "ROLE"),
]


def mask_text(text: str) -> tuple[str, int]:
    n = 0
    for rx, rep in MASK_PATTERNS:
        text, k = rx.subn(rep, text)
        n += k
    return text, n


def build_rows(episodes: list[dict], *, unit: str = "openings") -> list[dict]:
    """unit: openings (session-opening deliveries) | replies | all."""
    rows = []
    for ep in episodes:
        roles = ep["roles"]
        init_offers = {}
        for o in ep["offers"]:
            if o["offer_kind"] == "AGENT_ACT_INITIATION":
                init_offers[(int(o["coordination_iteration_id"]), o["sender_actor_id"])] = o
        for d in ep["deliveries"]:
            if unit == "openings" and d["kind"] != "initial":
                continue
            if unit == "replies" and d["kind"] == "initial":
                continue
            if d["kind"] == "initial":
                o = init_offers.get((d["cp"], d["sender"]))
                opp = Counter(o.get("topology_allowed_target_roles") or []) if o else Counter(roles[n] for n in ep["neighbours"][d["sender"]])
            else:
                opp = Counter([roles[d["receiver"]]])   # inside a session the partner is fixed
            rows.append({"episode": ep["label"], "task": ep["task_id"], "batch": ep["batch"], "cp": d["cp"],
                         "sender": d["sender"], "a": d["sender_role"], "b": d["receiver_role"], "receiver": d["receiver"],
                         "kind": d["kind"], "text": d["text"], "sha256": d["sha256"],
                         "opp": {r: int(opp.get(r, 0)) for r in ROLES}, "n_reachable_roles": len([r for r in ROLES if opp.get(r, 0) > 0]),
                         "delivery_event_id": d["delivery_event_id"], "session_id": d["session_id"]})
    return rows


def _p0_features(rows: list[dict]) -> np.ndarray:
    X = np.zeros((len(rows), 5 + 5 + 25))
    for i, r in enumerate(rows):
        a = RIDX[r["a"]]
        X[i, a] = 1.0
        for role, c in r["opp"].items():
            X[i, 5 + RIDX[role]] = c
            X[i, 10 + a * 5 + RIDX[role]] = c
    return X


def _fit_predict(train: list[dict], test: list[dict], with_text: bool, surface: str):
    """Returns per-test-row masked probability dicts (or a typed reason)."""
    texts_tr = [(mask_text(r["text"])[0] if surface == "ADDRESS_AND_ROLE_MASKED" else r["text"]) for r in train]
    texts_te = [(mask_text(r["text"])[0] if surface == "ADDRESS_AND_ROLE_MASKED" else r["text"]) for r in test]
    Xtr = sparse.csr_matrix(_p0_features(train))
    Xte = sparse.csr_matrix(_p0_features(test))
    vocab = None
    if with_text:
        vec = TfidfVectorizer(**TFIDF)
        Ttr = vec.fit_transform(texts_tr)
        Tte = vec.transform(texts_te)
        vocab = int(Ttr.shape[1])
        blocks_tr = [Ttr] + [sparse.diags([1.0 if r["a"] == role else 0.0 for r in train]) @ Ttr for role in ROLES]
        blocks_te = [Tte] + [sparse.diags([1.0 if r["a"] == role else 0.0 for r in test]) @ Tte for role in ROLES]
        Xtr = sparse.hstack([Xtr] + blocks_tr).tocsr()
        Xte = sparse.hstack([Xte] + blocks_te).tocsr()
    ytr = np.array([RIDX[r["b"]] for r in train])
    clf = LogisticRegression(**LOGREG).fit(Xtr, ytr)
    classes = list(clf.classes_)
    P = clf.predict_proba(Xte)
    out = []
    for i, r in enumerate(test):
        probs = {ROLES[c]: float(P[i, j]) for j, c in enumerate(classes)}
        feasible = [role for role in ROLES if r["opp"][role] > 0]
        masked = {role: probs.get(role, 0.0) for role in feasible}
        z = sum(masked.values())
        if RIDX[r["b"]] not in classes:
            out.append({"state": "LABEL_ABSENT_FROM_TRAINING_FOLD"})
            continue
        if z <= 0:
            out.append({"state": "NO_FEASIBLE_ROLE_WITH_TRAINING_SUPPORT"})
            continue
        masked = {k: v / z for k, v in masked.items()}
        out.append({"state": "OK", "p": masked, "p_true": masked.get(r["b"], 0.0),
                    "pred": max(masked.items(), key=lambda kv: (kv[1], kv[0]))[0]})
    conv = {"n_iter": int(np.max(clf.n_iter_)), "converged": bool(np.max(clf.n_iter_) < LOGREG["max_iter"]), "vocabulary": vocab,
            "n_features": int(Xtr.shape[1]), "classes_in_training": [ROLES[c] for c in classes]}
    return out, conv


def _ba(pairs):
    per = defaultdict(lambda: [0, 0])
    for t, p in pairs:
        per[t][1] += 1
        per[t][0] += (t == p)
    return (sum(c / n for c, n in per.values()) / len(per)) if per else None


def _macro_f1(pairs):
    if not pairs:
        return None
    labels = sorted({t for t, _ in pairs} | {p for _, p in pairs})
    fs = []
    for l in labels:
        tp = sum(1 for t, p in pairs if t == l and p == l)
        fp = sum(1 for t, p in pairs if t != l and p == l)
        fn = sum(1 for t, p in pairs if t == l and p != l)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(fs) / len(fs)


def run_m1(rows: list[dict], tasks: list[int], *, surface: str = "RAW", eligibility: str = "multi_role",
           reps: int = 10000, text_disjoint_training: bool = False) -> dict:
    """eligibility: multi_role (>= 2 reachable roles), singleton (== 1), any."""
    if eligibility == "multi_role":
        elig = [r for r in rows if r["n_reachable_roles"] >= 2]
    elif eligibility == "singleton":
        elig = [r for r in rows if r["n_reachable_roles"] == 1]
    else:
        elig = list(rows)
    per_task = {}
    oof = []
    conv = {"P0": [], "P1": []}
    shared_removed = 0
    for held in tasks:
        test = [r for r in elig if r["task"] == held]
        train = [r for r in elig if r["task"] != held]
        if text_disjoint_training:
            test_hashes = {r["sha256"] for r in rows if r["task"] == held}
            before = len(train)
            train = [r for r in train if r["sha256"] not in test_hashes]
            shared_removed += before - len(train)
        if not test:
            continue
        if len({r["b"] for r in train}) < 2:
            per_task[held] = {"status": "INSUFFICIENT_TRAINING_LABEL_SUPPORT", "n_test": len(test)}
            continue
        p0, c0 = _fit_predict(train, test, False, surface)
        p1, c1 = _fit_predict(train, test, True, surface)
        conv["P0"].append(c0)
        conv["P1"].append(c1)
        l0, l1, pairs0, pairs1, excluded = [], [], [], [], Counter()
        for r, q0, q1 in zip(test, p0, p1):
            if q0["state"] != "OK" or q1["state"] != "OK":
                excluded[q0["state"] if q0["state"] != "OK" else q1["state"]] += 1
                continue
            l0.append(-np.log(max(q0["p_true"], CLIP)))
            l1.append(-np.log(max(q1["p_true"], CLIP)))
            pairs0.append((r["b"], q0["pred"]))
            pairs1.append((r["b"], q1["pred"]))
            oof.append({"episode": r["episode"], "task": r["task"], "batch": r["batch"], "cp": r["cp"], "sender": r["sender"],
                        "a": r["a"], "b": r["b"], "kind": r["kind"], "delivery_event_id": r["delivery_event_id"],
                        "opp": r["opp"], "p0": q0["p"], "p1": q1["p"], "pred0": q0["pred"], "pred1": q1["pred"]})
        # hierarchical weighting: mean over eligible openings within an episode, then episodes of the task equal-weighted
        by_ep = defaultdict(lambda: [[], []])
        for r, q0, q1 in zip(test, p0, p1):
            if q0["state"] == "OK" and q1["state"] == "OK":
                by_ep[r["episode"]][0].append(-np.log(max(q0["p_true"], CLIP)))
                by_ep[r["episode"]][1].append(-np.log(max(q1["p_true"], CLIP)))
        ep_means = {e: (float(np.mean(a)), float(np.mean(b))) for e, (a, b) in by_ep.items() if a}
        h0 = float(np.mean([v[0] for v in ep_means.values()])) if ep_means else None
        h1 = float(np.mean([v[1] for v in ep_means.values()])) if ep_means else None
        per_task[held] = {"status": "OK", "n_test": len(test), "n_scored": len(l0), "excluded_typed": dict(excluded),
                          "n_episodes_scored": len(ep_means), "per_episode": {e: {"logloss_P0": v[0], "logloss_P1": v[1], "n": len(by_ep[e][0])} for e, v in ep_means.items()},
                          "logloss_P0": h0, "logloss_P1": h1,
                          "improvement_L0_minus_L1": ((h0 - h1) if h0 is not None else None),
                          "pooled_logloss_P0": float(np.mean(l0)) if l0 else None, "pooled_logloss_P1": float(np.mean(l1)) if l1 else None,
                          "pooled_improvement": (float(np.mean(l0) - np.mean(l1)) if l0 else None),
                          "BA_P0": _ba(pairs0), "BA_P1": _ba(pairs1), "macroF1_P0": _macro_f1(pairs0), "macroF1_P1": _macro_f1(pairs1),
                          "n_train": len(train)}
    ok_tasks = [t for t, v in per_task.items() if v.get("status") == "OK" and v.get("improvement_L0_minus_L1") is not None]
    diffs = {t: per_task[t]["improvement_L0_minus_L1"] for t in ok_tasks}
    mean_diff = float(np.mean(list(diffs.values()))) if diffs else None
    rng = random.Random(SEED)
    boots = []
    if diffs:
        vals = list(diffs.values())
        for _ in range(reps):
            boots.append(float(np.mean([vals[rng.randrange(len(vals))] for _ in vals])))
        boots.sort()
    jack = [float(np.mean([v for t2, v in diffs.items() if t2 != t])) for t in diffs] if len(diffs) > 1 else []
    pairs_all0 = [(o["b"], o["pred0"]) for o in oof]
    pairs_all1 = [(o["b"], o["pred1"]) for o in oof]

    def recall(pairs):
        return {r: ((sum(1 for t, p in pairs if t == r and p == r) / sum(1 for t, _ in pairs if t == r)) if any(t == r for t, _ in pairs) else None) for r in ROLES}

    def confusion(pairs):
        return {r: {c: sum(1 for t, p in pairs if t == r and p == c) for c in ROLES} for r in ROLES}

    support_pairs = Counter((o["a"], o["b"]) for o in oof)
    return {"surface": surface, "eligibility": eligibility, "text_disjoint_training": text_disjoint_training,
            "n_rows_all": len(rows), "n_eligible": len(elig), "coverage": (len(elig) / len(rows)) if rows else None,
            "n_scored": len(oof), "tasks_scored": ok_tasks, "per_task": per_task,
            "task_equal_weight_mean_improvement": mean_diff,
            "weighting": "episode mean of eligible openings -> episodes of a task equal-weighted -> tasks equal-weighted (pooled values kept per task as secondary)",
            "task_bootstrap_ci95": ([boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]] if boots else None),
            "jackknife_range": ([min(jack), max(jack)] if jack else None), "bootstrap": {"replicates": reps, "seed": SEED},
            "pooled": {"logloss_P0": float(np.mean([-np.log(max(o["p0"].get(o["b"], 0.0), CLIP)) for o in oof])) if oof else None,
                       "logloss_P1": float(np.mean([-np.log(max(o["p1"].get(o["b"], 0.0), CLIP)) for o in oof])) if oof else None,
                       "BA_P0": _ba(pairs_all0), "BA_P1": _ba(pairs_all1),
                       "macroF1_P0": _macro_f1(pairs_all0), "macroF1_P1": _macro_f1(pairs_all1),
                       "recall_P0": recall(pairs_all0), "recall_P1": recall(pairs_all1),
                       "confusion_P0": confusion(pairs_all0), "confusion_P1": confusion(pairs_all1)},
            "role_pair_support": {f"{a}->{b}": n for (a, b), n in sorted(support_pairs.items())},
            "receiver_role_support": dict(Counter(o["b"] for o in oof)),
            "convergence": {k: {"max_n_iter": max((c["n_iter"] for c in v), default=None),
                                "all_converged": all(c["converged"] for c in v) if v else None,
                                "vocabulary_range": [min((c["vocabulary"] or 0) for c in v), max((c["vocabulary"] or 0) for c in v)] if v else None}
                            for k, v in conv.items()},
            "shared_text_training_rows_removed": shared_removed,
            "interpretation": ("interval > 0: preliminary association evidence for this diagnostic and sample; includes 0: uncertain; "
                               "< 0: no improvement for this diagnostic; not evidence of an absent relation"),
            "oof": oof}


def mask_coverage(rows: list[dict]) -> dict:
    n_tokens = 0
    residual = []
    for r in rows:
        _, k = mask_text(r["text"])
        n_tokens += k
    # residual explicit addresses after masking: any remaining 'agent' followed by digit
    for r in rows[:2000]:
        m, _ = mask_text(r["text"])
        if re.search(r"agent\s?\d", m, re.IGNORECASE):
            residual.append(m[:160])
    return {"rows": len(rows), "tokens_masked": n_tokens, "tokens_masked_per_row": n_tokens / len(rows) if rows else None,
            "residual_address_examples": residual[:5], "patterns": [p.pattern for p, _ in MASK_PATTERNS]}


def cross_task_text_sharing(rows: list[dict]) -> dict:
    by_hash = defaultdict(set)
    for r in rows:
        by_hash[r["sha256"]].add(r["task"])
    shared = sum(1 for tasks in by_hash.values() if len(tasks) > 1)
    return {"distinct_texts": len(by_hash), "texts_shared_across_tasks": shared}


__all__ = ["build_rows", "run_m1", "mask_text", "mask_coverage", "cross_task_text_sharing", "LOGREG", "TFIDF", "SEED", "ROLES"]
