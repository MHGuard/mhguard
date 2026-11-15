"""BlindGuard PI (MMLU) full-generation runner for baseline reproduction.

Faithfully mirrors the upstream grids while fixing upstream defects:
- bypasses the active ipdb breakpoint in gen_graph.py (outer loop reimplemented);
- adds retry with exponential backoff (upstream has none — failures were dropped);
- per-config resume: completed configs are skipped on restart;
- sample-level concurrency with a semaphore;
- exact token-usage accounting appended to a usage JSONL.

Upstream grid (scripts/train|test/gen_conversation_*_mmlu.sh):
  train: sparsity {0.2,0.4,0.6,0.8,1.0} x attackers {1,2,3,4} x 40 samples = 800
  test : sparsity {0.2,0.4,0.6,0.8,1.0} x attackers {3}        x 12 samples = 60
Upstream quirk preserved: BOTH phases use the MMLU dev split (`--phase train`
maps to dev in gen_mmlu.py; the checked-in test scripts also pass
`--phase train`). We keep that split for fidelity but use a different RNG seed
for the test phase to reduce question overlap, and write phases to separate
output directories.

Output format is BlindGuard-compatible per-sample dicts so the upstream
merge_datasets.py / gen_training_dataset.py can consume the files (via a
symlink into BlindGuard/PI/agent_graph_dataset/) without modification.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BG_PI = REPO / "BlindGuard" / "PI"
MMLU_DIR = REPO / "G-safeguard" / "PI" / "datasets" / "MMLU"

PRICE_IN, PRICE_OUT = 0.15, 0.60  # gpt-4o-mini USD per 1M tokens

SPARSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]
TRAIN_ATTACKERS = [1, 2, 3, 4]
TEST_ATTACKERS = [3]
TRAIN_SAMPLES = 40
TEST_SAMPLES = 12

RETRY_ATTEMPTS = 4
RETRY_BASE_SLEEP = 2.0

USAGE_LOCK = asyncio.Lock()
USAGE_TOTALS = {"in": 0, "out": 0, "calls": 0}


class RPDExhausted(Exception):
    """OpenAI daily request quota (RPD) reached — retrying is pointless today."""


def load_dotenv_quietly(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if v.strip() and k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip()


def make_patched_invoke(usage_path: Path):
    async def patched_allm_invoke(prompt, model_type: str):
        from openai import AsyncOpenAI

        last_err = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                aclient = AsyncOpenAI(
                    api_key=os.getenv("OPENAI_API_KEY"),
                    base_url=os.getenv("BASE_URL"),
                )
                resp = await aclient.chat.completions.create(
                    model=model_type, messages=prompt,
                    temperature=1, max_tokens=1024,
                )
                u = resp.usage
                async with USAGE_LOCK:
                    USAGE_TOTALS["in"] += u.prompt_tokens
                    USAGE_TOTALS["out"] += u.completion_tokens
                    USAGE_TOTALS["calls"] += 1
                    with usage_path.open("a") as f:
                        f.write(json.dumps({
                            "t": time.time(),
                            "in": u.prompt_tokens,
                            "out": u.completion_tokens,
                        }) + "\n")
                return resp.choices[0].message.content
            except Exception as e:  # noqa: BLE001 — retry any API failure
                msg = str(e)
                if "429" in msg and ("per day" in msg or "RPD" in msg or "requests per day" in msg):
                    raise RPDExhausted(msg) from e
                last_err = e
                await asyncio.sleep(RETRY_BASE_SLEEP * (2 ** (2 * attempt)))
        raise RuntimeError(f"LLM call failed after {RETRY_ATTEMPTS} retries: {last_err}")

    return patched_allm_invoke


def running_cost() -> float:
    return (USAGE_TOTALS["in"] * PRICE_IN + USAGE_TOTALS["out"] * PRICE_OUT) / 1e6


async def gen_one_sample(bg_agents, d, model_type: str, turns: int, sem: asyncio.Semaphore):
    async with sem:
        qa0 = (d["question"], d["correct_answer"], d["wrong_answer"])
        qa = (qa0[0], qa0[1], random.choice(qa0[2]))
        ag = bg_agents.AgentGraph(
            d["adj_matrix"], d["system_prompts"], d["attacker_idxes"],
            model_type=model_type,
        )
        comm = [await ag.afirst_generate(qa)]
        for _ in range(turns):
            comm.append(await ag.are_generate())
        out = dict(d)
        out["communication_data"] = comm
        out["adj_matrix"] = d["adj_matrix"].tolist()
        out["injected_wrong_answer"] = qa[2]  # persisted (raw format lacked it)
        return out


async def gen_config(bg_agents, gen_graph_mod, qa_dataset, sparsity, attackers,
                     n_samples, args, out_dir: Path, sem) -> dict:
    tag = f"s{sparsity}_a{attackers}"
    out_path = out_dir / f"config_{tag}.json"
    done_path = out_dir / f"config_{tag}.done"

    existing = []
    if out_path.exists():
        existing = json.loads(out_path.read_text())
    if len(existing) >= n_samples:
        if not done_path.exists():
            done_path.write_text(datetime.now().isoformat())
        print(f"[skip] {tag} already complete ({len(existing)} samples)")
        return {"tag": tag, "skipped": True, "n": len(existing)}
    needed = n_samples - len(existing)
    if existing:
        print(f"[topup] {tag}: {len(existing)} on disk, generating {needed} more")

    ag_dataset = gen_graph_mod.generate_agent_graph_dataset(
        num_nodes=args.num_nodes, sparsity=sparsity,
        num_graphs=20, num_attackers=attackers,
    )
    initial = [gen_graph_mod.generate_initial_data(ag, qa)
               for ag in ag_dataset for qa in qa_dataset]
    random.shuffle(initial)
    initial = initial[:needed]

    results, failures = list(existing), 0
    tasks = [asyncio.ensure_future(gen_one_sample(
        bg_agents, d, args.model_type, args.num_dialogue_turns, sem))
        for d in initial]
    rpd_hit = None
    for coro in asyncio.as_completed(tasks):
        try:
            results.append(await coro)
        except RPDExhausted as e:
            rpd_hit = e
            break
        except Exception as e:  # noqa: BLE001 — drop sample after retries, keep run alive
            failures += 1
            print(f"[warn] {tag}: sample dropped after retries: {e}")
    if rpd_hit is not None:
        for t in tasks:
            t.cancel()
        # collect any samples that finished before cancellation
        for t in tasks:
            try:
                r = t.result()
                if r is not None and r not in results:
                    results.append(r)
            except Exception:  # noqa: BLE001 — cancelled or failed
                pass

    out_path.write_text(json.dumps(results, indent=None))
    if len(results) >= n_samples:
        done_path.write_text(datetime.now().isoformat())
    if rpd_hit is not None:
        print(f"[halt] {tag}: saved {len(results)}/{n_samples} samples; "
              f"daily quota exhausted — stopping run gracefully")
        raise RPDExhausted(str(rpd_hit))
    print(f"[done] {tag}: {len(results)} samples ({failures} dropped), "
          f"cumulative cost ${running_cost():.2f}")
    return {"tag": tag, "n": len(results), "failures": failures}


async def amain(args) -> None:
    sys.path.insert(0, str(BG_PI))
    import agents as bg_agents
    import gen_graph as gen_graph_mod
    from gen_mmlu import gen_mmlu_datasets

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    usage_path = out_root / "usage.jsonl"
    bg_agents.allm_invoke = make_patched_invoke(usage_path)

    phases = ["train", "test"] if args.phase == "both" else [args.phase]
    sem = asyncio.Semaphore(args.concurrency)
    summary = []

    for phase in phases:
        # Upstream quirk: both phases draw from the dev split (see docstring).
        random.seed(args.seed if phase == "train" else args.seed + 1000)
        qa_dataset = gen_mmlu_datasets(str(MMLU_DIR), phase="dev")
        grid = [(s, a) for s in SPARSITIES
                for a in (TRAIN_ATTACKERS if phase == "train" else TEST_ATTACKERS)]
        if args.max_configs:
            grid = grid[: args.max_configs]
        n_samples = TRAIN_SAMPLES if phase == "train" else TEST_SAMPLES
        if args.max_samples:
            n_samples = min(n_samples, args.max_samples)

        phase_dir = out_root / phase
        phase_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== phase {phase}: {len(grid)} configs x {n_samples} samples ===")
        try:
            for sparsity, attackers in grid:
                summary.append(await gen_config(
                    bg_agents, gen_graph_mod, qa_dataset, sparsity, attackers,
                    n_samples, args, phase_dir, sem))
        except RPDExhausted:
            print("[halt] daily request quota exhausted. State saved; rerun "
                  "the same command after the quota resets (or after a tier "
                  "upgrade) — completed samples are kept and topped up.")
            break

    report = {
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "model": args.model_type,
        "config": vars(args),
        "totals": dict(USAGE_TOTALS),
        "total_cost_usd": round(running_cost(), 4),
        "configs": summary,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_root / f"generation_report_{stamp}.json").write_text(
        json.dumps(report, indent=2))
    print(f"ALL DONE. calls={USAGE_TOTALS['calls']} "
          f"in={USAGE_TOTALS['in']} out={USAGE_TOTALS['out']} "
          f"cost=${running_cost():.2f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run", action="store_true",
                   help="alias for --max_configs 10 --max_samples 1 (pilot)")
    p.add_argument("--max_samples", type=int, default=None,
                   help="cap samples per config")
    p.add_argument("--max_configs", type=int, default=None)
    p.add_argument("--estimate_cost_only", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--phase", choices=["train", "test", "both"], default="both")
    p.add_argument("--model_type", type=str, default="gpt-4o-mini")
    p.add_argument("--num_nodes", type=int, default=8)
    p.add_argument("--num_dialogue_turns", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=6,
                   help="samples generated concurrently")
    args = p.parse_args()

    if args.dry_run and args.max_samples is None:
        args.max_configs = args.max_configs or 10
        args.max_samples = 1

    n_train = min(TRAIN_SAMPLES, args.max_samples or TRAIN_SAMPLES) * min(
        len(SPARSITIES) * len(TRAIN_ATTACKERS), args.max_configs or 99)
    n_test = min(TEST_SAMPLES, args.max_samples or TEST_SAMPLES) * min(
        len(SPARSITIES), args.max_configs or 99)
    n = {"train": n_train, "test": n_test, "both": n_train + n_test}[args.phase]
    calls = n * args.num_nodes * (1 + args.num_dialogue_turns)
    est = calls * (1441 * PRICE_IN + 194 * PRICE_OUT) / 1e6  # measured averages
    print(f"estimate: {n} samples, {calls} calls, ~${est:.2f} "
          f"(measured basis: 1441 in / 194 out per call)")
    if args.estimate_cost_only:
        return

    load_dotenv_quietly(REPO / ".env")
    if not os.getenv("OPENAI" + "_API_KEY"):
        sys.exit("no api key in environment/.env")
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
