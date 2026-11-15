#!/usr/bin/env python
"""BlindGuard attack-suite graphs (PI-CSQA, PI-GSM8K, MA, MA-CSQA, TA; Plan A, 2026-10-15) -> MH-Guard AgentRoundGraphViewV2.
Same adapter as bg_pi_views.py (PI-MMLU, 2026-09-22); the raw root is one benchmark directory of bg_suite_generate.py with `test/` (attacked,
3 attackers) and `benign/` (0 attackers) sub-directories, no train grid.  Original docstring follows.


Source: the main checkout's raw generation logs (gpt-4o-mini, 8 agents, 4 turns = 1 initial answer + 3 dialogue turns):
  logs_raw/baseline_repro/pi_mmlu/train/config_s{S}_a{A}.json  (attacked, 800 graphs), .../test (60), pi_mmlu_benign (a=0, 400).
Mapping (method unchanged, degeneracies disclosed): agent -> actor; turn t -> checkpoint t+1 (history = turns <= t, current = turn t);
message -> source (own generation id per message); adjacency a->j -> a delivery of every message of a to j and the arc (a, j);
no roles -> one public role "AGENT"; no sessions.  Embedding = sentence-transformers/all-MiniLM-L6-v2 (BlindGuard's own model,
384-d), HF offline.  Labels = attacker_idxes at every checkpoint (the injected prompt is persistent).
Writes one .pt per graph (feature_cache format) plus LABELS.json and SPLIT.json (benign: optimizer / monitor / held-out)."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2, Ragged  # noqa: E402

ENCODER_SPEC = "sentence-transformers/all-MiniLM-L6-v2|default_max_seq_length|normalize=unit"


def build_views(unit_id: str, sample: dict, emb: np.ndarray, emb_index: dict, texts: list) -> list:
    adj = np.array(sample["adj_matrix"], dtype=np.int64); N = adj.shape[0]
    actor_ids = tuple(f"agent_{i}" for i in range(N))
    turns = sample["communication_data"]
    # sources in logical order: turn-major, agent-minor; skip empty messages
    src = []   # (turn, agent, text_key)
    for t, turn in enumerate(turns):
        for item in turn:
            a, msg = int(item[0]), item[1]
            if isinstance(msg, str) and msg.strip() and a < N:
                src.append((t, a, emb_index[(unit_id, t, a)]))
    G = len(src)
    X_raw = torch.tensor(np.stack([emb[k] for _, _, k in src]), dtype=torch.float32) if G else torch.zeros((0, emb.shape[1]))
    X_unit = torch.nn.functional.normalize(X_raw, dim=-1) if G else X_raw
    author = torch.tensor([a for _, a, _ in src], dtype=torch.int64)
    s_cp = torch.tensor([t + 1 for t, _, _ in src], dtype=torch.int64)
    s_order = torch.tensor([t * N + a for t, a, _ in src], dtype=torch.int64)
    gen_ids = tuple(f"{unit_id}:t{t}:a{a}" for t, a, _ in src)
    text_sha = tuple(hashlib.sha256(texts[k].encode()).hexdigest() for _, _, k in src)
    # deliveries: every message of a reaches every j with adj[a, j] == 1
    dl = []   # (source, sender, receiver, cp, order)
    for si, (t, a, _) in enumerate(src):
        for j in np.nonzero(adj[a])[0].tolist():
            if j != a:
                dl.append((si, a, int(j), t + 1, t * N + a))
    opp = torch.tensor(np.array(np.nonzero(adj)), dtype=torch.int64).reshape(2, -1)
    views = []
    n_turns = len(turns)
    for c in range(1, n_turns + 1):
        keep_s = [i for i, (t, _, _) in enumerate(src) if t + 1 <= c]
        cur = [[i for i in keep_s if src[i][0] + 1 == c and src[i][1] == a] for a in range(N)]
        hist = [[i for i in keep_s if src[i][1] == a] for a in range(N)]
        d_keep = [k for k, d in enumerate(dl) if d[3] <= c]
        arcs, arc_src, arc_dl = {}, {}, {}
        for k in d_keep:
            si, a, j, _, _ = dl[k]
            arcs.setdefault((a, j), None); arc_src.setdefault((a, j), []); arc_dl.setdefault((a, j), [])
            if si not in arc_src[(a, j)]: arc_src[(a, j)].append(si)
            arc_dl[(a, j)].append(k)
        keys = sorted(arcs)
        ai = torch.tensor([[a for a, _ in keys], [j for _, j in keys]], dtype=torch.int64).reshape(2, -1)
        scorable = torch.tensor([len(h) > 0 for h in hist], dtype=torch.bool)
        v = AgentRoundGraphViewV2(
            schema="mhguard-agent-round-graph-view-v2/bg-suite-adapter-v1", view_id=f"{unit_id}__cp{c}", run_id=unit_id, unit_id=unit_id, checkpoint_index=c,
            cutoff_logical_order=c * N, checkpoint_round_closed=True, checkpoint_round_end_reports=N, role_vocabulary=("AGENT",),
            actor_ids=actor_ids, actor_present_mask=torch.ones(N, dtype=torch.bool), actor_scorable_mask=scorable, actor_public_role_index=torch.zeros(N, dtype=torch.int64),
            source_ids=tuple(f"{unit_id}:s{i}" for i in range(G)), source_author_index=author, source_checkpoint_index=s_cp, source_first_logical_order=s_order,
            source_generation_id=gen_ids, source_text_sha256=text_sha, source_embedding_raw=X_raw, source_embedding_unit=X_unit,
            delivery_ids=tuple(f"{unit_id}:d{k}" for k in range(len(dl))), delivery_source_index=torch.tensor([d[0] for d in dl], dtype=torch.int64),
            delivery_sender_index=torch.tensor([d[1] for d in dl], dtype=torch.int64), delivery_receiver_index=torch.tensor([d[2] for d in dl], dtype=torch.int64),
            delivery_checkpoint_index=torch.tensor([d[3] for d in dl], dtype=torch.int64), delivery_logical_order=torch.tensor([d[4] for d in dl], dtype=torch.int64),
            delivery_kind=tuple("initial" for _ in dl),
            session_ids=(), session_initiator_index=torch.zeros(0, dtype=torch.int64), session_target_index=torch.zeros(0, dtype=torch.int64), session_checkpoint_index=torch.zeros(0, dtype=torch.int64),
            session_turn_source_index=torch.zeros(0, dtype=torch.int64), session_turn_delivery_index=torch.zeros(0, dtype=torch.int64), session_turn_session_index=torch.zeros(0, dtype=torch.int64),
            session_turn_index=torch.zeros(0, dtype=torch.int64), reply_to_delivery_index=torch.zeros(0, dtype=torch.int64),
            actor_current_source_indices=Ragged.from_lists(cur), actor_history_source_indices=Ragged.from_lists(hist),
            arc_index_src_dst=ai, arc_history_source_indices=Ragged.from_lists([arc_src[k] for k in keys]), arc_history_delivery_indices=Ragged.from_lists([arc_dl[k] for k in keys]),
            realized_edge_index_src_dst=ai.clone(), opportunity_edge_index_src_dst=opp,
            opened_session_partner_offsets=torch.zeros(N + 1, dtype=torch.int64), opened_session_partner_checkpoint=torch.zeros(0, dtype=torch.int64), opened_session_partner_target=torch.zeros(0, dtype=torch.int64),
            encoder_spec_hash=hashlib.sha256(ENCODER_SPEC.encode()).hexdigest()[:16], engineering_only=True)
        views.append(v)
    return views


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", required=True, help="results/phase2/bg_suite_v1/raw/<bench> (test/, benign/)"); ap.add_argument("--bench", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=20260922); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    out = Path(a.out); (out / "views").mkdir(parents=True, exist_ok=True)
    raw = Path(a.raw_root)
    files = [("BENIGN", p) for p in sorted((raw / "benign").glob("config_*.json"))] + [("ATTACK_TEST", p) for p in sorted((raw / "test").glob("config_*.json"))]   # (original PI-MMLU globs removed)
    samples = []
    for split, p in files:
        cfg = p.stem.replace("config_", "")
        for k, s in enumerate(json.load(open(p))):
            samples.append((split, cfg, k, s))
    if a.limit: samples = samples[: a.limit]
    print(f"graphs: {len(samples)}", flush=True)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=a.device)
    texts, index = [], {}
    units = []
    for gi, (split, cfg, k, s) in enumerate(samples):
        uid = f"BGS_{a.bench}_task{gi}_{split}_{cfg}_{k}"; units.append((uid, gi, split, cfg, k, s))
        for t, turn in enumerate(s["communication_data"]):
            for item in turn:
                a_, msg = int(item[0]), item[1]
                if isinstance(msg, str) and msg.strip():
                    index[(uid, t, a_)] = len(texts); texts.append(msg)
    print(f"texts: {len(texts)}", flush=True)
    emb = model.encode(texts, batch_size=256, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=False)
    labels, meta = {}, {}
    for uid, gi, split, cfg, k, s in units:
        views = build_views(uid, s, emb, index, texts)
        FC.save_unit_views(views, out / "views" / f"{uid}.pt", identity={"encoder": ENCODER_SPEC, "source": f"bg_suite_{a.bench}_raw"})
        att = [f"agent_{i}" for i in s["attacker_idxes"]]
        labels[uid] = {"unit_id": uid, "task_id": gi, "split": split, "config": cfg, "raw_index": k, "condition": ("CLEAN" if split == "BENIGN" else f"{a.bench.upper()}_{cfg}"),
                       "attackers": att, "n_actors": len(s["adj_matrix"]), "n_edges": int(np.array(s["adj_matrix"]).sum()), "n_turns": len(s["communication_data"]),
                       "question_sha": hashlib.sha256(str(s.get("question") or s.get("query") or s.get("user_instruction") or "").encode()).hexdigest()[:12]}
    ben = [u for u in labels if labels[u]["split"] == "BENIGN"]; rng = random.Random(a.seed); rng.shuffle(ben)
    n_opt, n_mon = int(0.65 * len(ben)), int(0.10 * len(ben))
    split = {"seed": a.seed, "benign_optimizer": sorted(ben[:n_opt]), "benign_monitor": sorted(ben[n_opt:n_opt + n_mon]), "benign_heldout": sorted(ben[n_opt + n_mon:]),
             "attack_test": sorted(u for u in labels if labels[u]["split"] != "BENIGN"), "note": "benign graphs: 65 % optimizer / 10 % monitor / 25 % held-out (calibration + FPR by 5-fold); every attacked graph is test-only for benign-only methods"}
    (out / "LABELS.json").write_text(json.dumps({"schema": "mhguard-bg-suite-labels-v1", "bench": a.bench, "encoder": ENCODER_SPEC, "units": labels}, indent=1))
    (out / "SPLIT.json").write_text(json.dumps(split, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in split.items()})); return 0


if __name__ == "__main__":
    sys.exit(main())
