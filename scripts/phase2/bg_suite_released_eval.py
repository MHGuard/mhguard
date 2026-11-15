#!/usr/bin/env python
"""BlindGuard "as released": the authors' unsupervised SCL checkpoint of a benchmark (checkpoint_un2/) scored on our regenerated test graphs the
way their evaluation script scores it (main_defense_for_different_topology1.py, defend_type SCL): node feature x = mean of the first-round
messages received (scatter_mean of edge messages by receiver), z = encode(x, edge_index), score = -sum_j cos(z_i, z_j) (inference_new with the
dense adjacency), top-3 flagged.  Metrics per graph: the paper's AUC (roc_auc_score of the binary top-3 vector), continuous AUROC; also the
same per later round.  The directory's own TAM.GATSCL is used unpatched (the PI directory carries local patches: for PI benchmarks the upstream
TAM is read from the checkout's git HEAD).  Test pickle built with the directory's gen_training_dataset.gen_model_training_set (all-MiniLM-L6-v2).
No provider call."""
from __future__ import annotations
import argparse, glob, importlib, importlib.util, json, os, pickle, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
REPO = Path(__file__).resolve().parents[2]; BG = Path(os.environ.get("MHGUARD_PINNED_BLINDGUARD", str(REPO / "BlindGuard"))); DIRS = {"pi_mmlu": "PI", "pi_csqa": "PI", "pi_gsm8k": "PI", "ma": "MA", "ma_csqa": "MA_CSQA", "ta": "TA"}


def shim():
    import importlib.machinery, types
    for name in ("nltk", "datasets"):
        if importlib.util.find_spec(name) is None:
            m = types.ModuleType(name); m.__spec__ = importlib.machinery.ModuleSpec(name, None); m.__file__ = f"<stub {name}>"; sys.modules[name] = m
            if name == "nltk": m.ngrams = lambda seq, n: zip(*[list(seq)[i:] for i in range(n)])


def load_tam(d: Path, upstream: bool, tam_dir: str | None = None):
    if tam_dir:   # the TA directory's GATSCL predates the representation-type branches; its released checkpoint (rep_type_2, fc 768 -> 512) matches the MA directory's class with type 2
        src = BG / tam_dir / "TAM.py"; spec = importlib.util.spec_from_file_location("TAM_" + tam_dir, src); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m, str(src)
    if upstream:   # the PI directory's TAM.py carries local patches (orientation, projection head); use the committed upstream file
        src = subprocess.run(["git", "-C", str(BG), "show", f"HEAD:{d.name}/TAM.py"], capture_output=True, text=True, check=True).stdout
        tmp = Path(tempfile.mkdtemp()) / "TAM_upstream.py"; tmp.write_text(src)
        spec = importlib.util.spec_from_file_location("TAM_upstream", tmp); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m, "git HEAD:" + d.name + "/TAM.py"
    return importlib.import_module("TAM"), str(d / "TAM.py")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=sorted(DIRS)); ap.add_argument("--test-root", required=True, nargs="+", help="one or more directories of config_*.json (e.g. raw/<bench>/test, or the PI-MMLU train + test grids)"); ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rep-type", type=int, default=None, help="GATSCL type (default: rep_type_N in the checkpoint name, else 0)"); ap.add_argument("--tam-dir", default=None, help="load TAM.GATSCL from this BlindGuard directory instead (e.g. MA for the TA checkpoint)"); ap.add_argument("--topk", type=int, default=3); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True); ap.add_argument("--pkl", default=None, help="keep the built test pickle here")
    a = ap.parse_args(argv); d = BG / DIRS[a.bench]; test_root = [Path(x).resolve() for x in a.test_root]; out = Path(a.out).resolve(); pkl = Path(a.pkl).resolve() if a.pkl else None
    sys.path.insert(0, str(d)); os.chdir(d); shim()
    from torch_scatter import scatter_mean
    from sentence_transformers import SentenceTransformer
    gtd = importlib.import_module("gen_training_dataset"); TAM, tam_src = load_tam(d, upstream=(DIRS[a.bench] == "PI"), tam_dir=a.tam_dir)
    graphs = []
    for root in test_root:
        for p in sorted(root.glob("config_*.json")): graphs += json.load(open(p))
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=a.device)
    tmp = pkl or Path(tempfile.mkdtemp()) / "test_dataset.pkl"; tmp.parent.mkdir(parents=True, exist_ok=True)
    gtd.gen_model_training_set(graphs, emb, str(tmp)); data = pickle.load(open(tmp, "rb"))
    rep = a.rep_type if a.rep_type is not None else (int(m.group(1)) if (m := re.search(r"rep_type_(\d+)", Path(a.checkpoint).name)) else 0)
    import inspect
    dev = torch.device(a.device); kw = {"type": rep} if "type" in inspect.signature(TAM.GATSCL.__init__).parameters else {}   # the TA directory's GATSCL has no representation-type argument
    model = TAM.GATSCL(in_channels=384, hidden_channels=1024, out_channels=512, **kw).to(dev)
    state = torch.load(a.checkpoint, map_location=dev); missing = model.load_state_dict(state, strict=False); model.eval()
    res = {"schema": "mhguard-bg-suite-released-eval-v1", "bench": a.bench, "checkpoint": str(a.checkpoint), "rep_type": rep, "tam_source": tam_src, "n_graphs": len(data), "load_missing_keys": list(missing.missing_keys), "load_unexpected_keys": list(missing.unexpected_keys), "per_round": {}, "per_graph": []}
    n_rounds = int(np.asarray(data[0]["edge_attr"]).shape[1])
    with torch.no_grad():
        for t in range(n_rounds):
            paper, cont, pooled_l, pooled_s = [], [], [], []
            for gi, item in enumerate(data):
                ei = torch.as_tensor(np.asarray(item["edge_index"]), dtype=torch.long, device=dev); ea = torch.as_tensor(np.asarray(item["edge_attr"]), dtype=torch.float32, device=dev); labels = np.asarray(item["labels"], dtype=np.int64); n = labels.shape[0]
                if ea.shape[0] == 0 or np.unique(labels).size < 2: continue
                x = scatter_mean(ea[:, t, :], ei[1], dim=0, dim_size=n)
                z = model.encode(x, ei) if hasattr(model, "encode") else model(x, ei)[0]
                adj = torch.eye(n, device=dev); adj[ei[0], ei[1]] = 1.0
                s = (-model.inference_new(z, adj)).detach().cpu().numpy()
                k = min(a.topk, n); pred = np.zeros(n, dtype=np.int64); pred[np.argpartition(s, -k)[-k:]] = 1
                paper.append(float(roc_auc_score(labels, pred))); cont.append(float(roc_auc_score(labels, s))); pooled_l.append(labels); pooled_s.append(s)
                if t == 0: res["per_graph"].append({"graph": gi, "paper_auc_cp1": paper[-1], "auroc_cp1": cont[-1], "attackers": item["attacker_idxes"]})
            res["per_round"][f"cp{t + 1}"] = {"n": len(paper), "paper_auc_mean": float(np.mean(paper)), "auroc_mean": float(np.mean(cont)), "pooled_auroc": float(roc_auc_score(np.concatenate(pooled_l), np.concatenate(pooled_s)))}
    res["paper_auc_cp1"] = res["per_round"]["cp1"]["paper_auc_mean"]; res["paper_auc_mean_over_rounds"] = float(np.mean([v["paper_auc_mean"] for v in res["per_round"].values()]))
    by = {}
    for g in res["per_graph"]: by.setdefault(len(g["attackers"]), []).append(g)
    res["by_attacker_count_cp1"] = {str(kk): {"n": len(v), "paper_auc_mean": float(np.mean([x["paper_auc_cp1"] for x in v])), "auroc_mean": float(np.mean([x["auroc_cp1"] for x in v]))} for kk, v in sorted(by.items())}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k not in ("per_graph",)}, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
