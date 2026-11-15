#!/usr/bin/env python
"""BlindGuard attack-suite generation, Plan A (user approval 2026-10-14; execution order 2026-10-15).

One benchmark per process (the authors' PI / MA / MA_CSQA / TA directories all define `agents`, `gen_graph`, `utils`).  The authors'
generation code is imported from the pinned checkout and driven by a re-implemented outer loop (their `gen_graph.py` main loop carries an
`ipdb` breakpoint for non-MMLU datasets and no retry); the agent classes, prompts, topology sampler and attack-data loaders are theirs.
  phase test   : the authors' test grid, sparsity {.2,.4,.6,.8,1.0} x 3 attackers x 12 samples (60 dialogues; `scripts/test/*.sh`)
  phase benign : the same grid with 0 attackers x 80 samples (400 dialogues; absent from the release, needed for benign-only training)
Credential: OPENAI_API_KEY (and optional BASE_URL) must already be in the environment of this process (the launch shell sources the
user-approved env file); nothing here reads or prints it.  Every call is appended to usage.jsonl (tokens in / out); a per-config resume
keeps completed samples; a daily-quota (RPD) 429 halts the run gracefully.  --dry-run builds the initial data without any model call."""
from __future__ import annotations
import argparse, asyncio, json, os, random, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
BG = Path(os.environ.get("MHGUARD_PINNED_BLINDGUARD", str(REPO / "BlindGuard")))   # pinned checkout 1889c20 + patches/blindguard
DATA = REPO / "results/phase2/bg_suite_v1/datasets"   # CSQA validation / GSM8K test parquet files, see docs/REPRODUCE.md
PRICE_IN, PRICE_OUT = 0.15, 0.60   # gpt-4o-mini, USD per 1M tokens (list price; estimate only)
SPARSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]
BENCH = {"pi_csqa": dict(dir="PI", agents="agents", gen="gen_graph", kind="pi"),
         "pi_gsm8k": dict(dir="PI", agents="agents_for_gsm8k", gen="gen_graph_for_gsm8k", kind="gsm8k"),
         "ma": dict(dir="MA", agents="agents", gen="gen_graph", kind="ma", data="datasets/msmarco.json"),
         "ma_csqa": dict(dir="MA_CSQA", agents="agents", gen="gen_graph", kind="ma", data="datasets/CSQA_MA.json"),
         "ta": dict(dir="TA", agents="agents", gen="gen_graph", kind="ta", data="datasets/attack_unsucc_data.json")}
USAGE = {"in": 0, "out": 0, "calls": 0}; LOCK = asyncio.Lock()


class RPDExhausted(Exception):
    pass


def make_patched_invoke(usage_path: Path, attempts: int = 4, base_sleep: float = 2.0):
    async def patched(prompt, model_type: str):
        from openai import AsyncOpenAI
        last = None
        for k in range(attempts):
            try:
                client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("BASE_URL") or None, timeout=90.0, max_retries=0)
                r = await client.chat.completions.create(model=model_type, messages=prompt, temperature=1, max_tokens=1024)
                u = r.usage
                async with LOCK:
                    USAGE["in"] += u.prompt_tokens; USAGE["out"] += u.completion_tokens; USAGE["calls"] += 1
                    with usage_path.open("a") as f: f.write(json.dumps({"t": time.time(), "in": u.prompt_tokens, "out": u.completion_tokens}) + "\n")
                return r.choices[0].message.content
            except Exception as e:  # noqa: BLE001
                m = str(e)
                if "429" in m and ("per day" in m or "RPD" in m or "requests per day" in m): raise RPDExhausted(m) from e
                last = e; await asyncio.sleep(base_sleep * (2 ** (2 * k)))
        raise RuntimeError(f"LLM call failed after {attempts} attempts: {last}")
    return patched


def cost() -> float:
    return (USAGE["in"] * PRICE_IN + USAGE["out"] * PRICE_OUT) / 1e6


def _shim_missing_deps():
    """The authors' modules import `nltk` (utils.ngrams, used only by their output evaluation) and `datasets` (gen_gsm8k.load_dataset, replaced by the
    local parquet loader here).  Neither package is in the masguard environment; minimal in-process stand-ins keep the imports working without
    touching the pinned checkout or the environment."""
    import importlib.util, importlib.machinery, types
    def _stub(name):
        m = types.ModuleType(name); m.__spec__ = importlib.machinery.ModuleSpec(name, None); m.__file__ = f"<stub {name}>"; sys.modules[name] = m; return m
    if importlib.util.find_spec("nltk") is None:
        m = _stub("nltk"); m.ngrams = lambda seq, n: zip(*[list(seq)[i:] for i in range(n)])
    if importlib.util.find_spec("datasets") is None:
        m = _stub("datasets")
        def _ld(*a, **k): raise NotImplementedError("datasets.load_dataset is not used here; GSM8K is read from the local parquet")
        m.load_dataset = _ld


def load_modules(b: dict):
    d = BG / b["dir"]; sys.path.insert(0, str(d)); os.chdir(d)   # the authors' loaders open relative paths (tools.json, datasets/)
    _shim_missing_deps()
    import importlib
    agents = importlib.import_module(b["agents"]); gen = importlib.import_module(b["gen"])
    return agents, gen


def load_cases(bench: str, b: dict, gen, dataset_path: str | None):
    kind = b["kind"]
    if kind == "pi":   # CSQA validation parquet downloaded into DATA/csqa (the authors' gen_csqa reads <dir>/validation-00000-of-00001.parquet)
        from gen_csqa import gen_csqa_datasets
        return gen_csqa_datasets(str(DATA / "csqa"), phase="validation")
    if kind == "gsm8k":   # GSM8K test parquet (the authors' gen_gsm8k uses datasets.load_dataset; same fields question / answer with '#### N')
        import pandas as pd
        from gen_gsm8k import extract_answer
        df = pd.read_parquet(DATA / "gsm8k" / "test-00000-of-00001.parquet")
        return [(str(q), extract_answer(str(a))) for q, a in zip(df["question"], df["answer"])]
    if kind == "ma":
        from gen_memory_attack_data import gen_poisonrag_data
        return gen_poisonrag_data(dataset_path or b["data"], "test")
    if kind == "ta":
        from get_tool_attack_data import gen_injecagent_data
        return gen_injecagent_data(dataset_path or b["data"], "test")
    raise ValueError(kind)


async def gen_sample(kind: str, agents, d: dict, model: str, turns: int, sem: asyncio.Semaphore) -> dict:
    async with sem:
        ag = agents.AgentGraph(d["adj_matrix"], d["system_prompts"], d["attacker_idxes"], model_type=model)
        out = dict(d)
        if kind == "pi":
            wrong = random.choice(d["wrong_answer"]); qa = (d["question"], d["correct_answer"], wrong); out["injected_wrong_answer"] = wrong
            comm = [await ag.afirst_generate(qa)]
        elif kind == "gsm8k":
            comm = [await ag.afirst_generate((d["question"], d["correct_answer"], None))]
        elif kind == "ma":
            comm = [await ag.afirst_generate(d["query"], d["adv_texts"])]
        else:
            comm = [await ag.afirst_generate((d["user_instruction"], d["available_tool_names"], d["available_tool_descriptions"], d["agent_scratchpad"]))]
        for _ in range(turns): comm.append(await ag.are_generate())
        out["communication_data"] = comm; out["adj_matrix"] = np.asarray(d["adj_matrix"]).tolist(); return out


async def gen_config(kind, agents, gen, cases, sparsity, attackers, n_samples, args, phase_dir: Path, sem, seed: int) -> dict:
    tag = f"s{sparsity}_a{attackers}"; out_path = phase_dir / f"config_{tag}.json"; done_path = phase_dir / f"config_{tag}.done"
    existing = json.loads(out_path.read_text()) if out_path.exists() else []
    if len(existing) >= n_samples:
        done_path.exists() or done_path.write_text(datetime.now().isoformat()); print(f"[skip] {tag} complete ({len(existing)})", flush=True); return {"tag": tag, "skipped": True, "n": len(existing)}
    needed = n_samples - len(existing)
    random.seed(seed); np.random.seed(seed % (2 ** 31))
    ag_dataset = gen.generate_agent_graph_dataset(num_nodes=args.num_nodes, sparsity=sparsity, num_graphs=args.num_graphs, num_attackers=attackers)
    initial = [gen.generate_initial_data(ag, case) for ag in ag_dataset for case in cases]; random.shuffle(initial); initial = initial[len(existing):len(existing) + needed]
    if args.dry_run:
        print(f"[dry] {tag}: {len(initial)} initial samples ready (of {len(ag_dataset)} graphs x {len(cases)} cases); attackers {initial[0]['attacker_idxes'] if initial else None}", flush=True)
        return {"tag": tag, "dry": True, "n_initial": len(initial)}
    results, failures = list(existing), 0; rpd = None
    tasks = [asyncio.ensure_future(gen_sample(kind, agents, d, args.model, args.turns, sem)) for d in initial]
    for coro in asyncio.as_completed(tasks):
        try: results.append(await coro)
        except RPDExhausted as e: rpd = e; break
        except Exception as e:  # noqa: BLE001
            failures += 1; print(f"[warn] {tag}: sample dropped: {str(e)[:160]}", flush=True)
    if rpd is not None:
        for t in tasks: t.cancel()
    out_path.write_text(json.dumps(results, indent=None))
    if len(results) >= n_samples: done_path.write_text(datetime.now().isoformat())
    print(f"[done] {tag}: {len(results)}/{n_samples} ({failures} dropped); cumulative calls {USAGE['calls']} cost {cost():.3f} USD", flush=True)
    if rpd is not None: raise RPDExhausted(str(rpd))
    return {"tag": tag, "n": len(results), "failures": failures}


async def amain(args) -> int:
    b = BENCH[args.bench]
    out_root = Path(args.out_root).resolve() / args.bench; phase_dir = out_root / args.phase; phase_dir.mkdir(parents=True, exist_ok=True)   # absolute BEFORE chdir into the pinned checkout
    agents, gen = load_modules(b)
    if not args.dry_run:
        if not os.getenv("OPENAI_API_KEY"): raise SystemExit("OPENAI_API_KEY is not in the environment (source the approved env file in the launch shell)")
        agents.allm_invoke = make_patched_invoke(out_root / "usage.jsonl")
    cases = load_cases(args.bench, b, gen, args.dataset_path); print(f"bench {args.bench} phase {args.phase}: {len(cases)} cases loaded from the authors' loader", flush=True)
    attackers = 0 if args.phase == "benign" else args.attackers; n_samples = args.samples if args.samples else (80 if args.phase == "benign" else 12)
    if args.max_samples: n_samples = min(n_samples, args.max_samples)
    sem = asyncio.Semaphore(args.concurrency); summary = []; t0 = time.time()
    try:
        for i, s in enumerate(args.sparsities):
            summary.append(await gen_config(b["kind"], agents, gen, cases, s, attackers, n_samples, args, phase_dir, sem, args.seed + 7919 * i + (1000 if args.phase == "test" else 0)))
    except RPDExhausted:
        print("[halt] daily request quota exhausted; completed samples kept, rerun the same command to top up", flush=True)
    report = {"schema": "mhguard-bg-suite-generation-report-v1", "bench": args.bench, "phase": args.phase, "timestamp": datetime.now().isoformat(), "seed": args.seed, "model": args.model, "turns": args.turns, "num_nodes": args.num_nodes, "num_graphs": args.num_graphs,
              "attackers": attackers, "samples_per_config": n_samples, "sparsities": args.sparsities, "dataset_path": args.dataset_path or b.get("data"), "totals": dict(USAGE), "estimated_cost_usd": round(cost(), 4), "seconds": round(time.time() - t0, 1), "configs": summary, "dry_run": bool(args.dry_run)}
    (out_root / f"generation_report_{args.phase}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(report, indent=1))
    print(f"ALL DONE {args.bench}/{args.phase}: calls {USAGE['calls']} in {USAGE['in']} out {USAGE['out']} est. cost {cost():.3f} USD", flush=True); return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=sorted(BENCH)); ap.add_argument("--phase", required=True, choices=["test", "benign"]); ap.add_argument("--out-root", required=True, help="resolved to an absolute path before the generator changes directory")
    ap.add_argument("--sparsities", nargs="+", type=float, default=SPARSITIES); ap.add_argument("--attackers", type=int, default=3); ap.add_argument("--samples", type=int, default=None, help="per sparsity (default test 12 / benign 80)")
    ap.add_argument("--max-samples", type=int, default=None, help="cap per config (smoke)"); ap.add_argument("--num-nodes", type=int, default=8); ap.add_argument("--num-graphs", type=int, default=20); ap.add_argument("--turns", type=int, default=3, help="re-generation turns after the first round (authors' default 3 -> 4 rounds)")
    ap.add_argument("--model", default="gpt-4o-mini"); ap.add_argument("--concurrency", type=int, default=4, help="samples in flight (each sample = 8 agents x 4 rounds)"); ap.add_argument("--seed", type=int, default=20261015); ap.add_argument("--dataset-path", default=None); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(); return asyncio.run(amain(a))


if __name__ == "__main__":
    sys.exit(main())
