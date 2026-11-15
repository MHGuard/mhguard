"""Generate benign-only (num_attackers=0) PI-MMLU dialogues for the definitive
SCL-gap test. Algorithm 1 trains on NORMAL MAS graphs; repo's PI scripts only
emit attacker-laden dialogues, so this fills the missing benign-train step
(present in MA_CSQA README, absent in PI README).

Reuses run_pi_generation's patched invoke (retry, usage accounting, RPD halt)
and top-up resume. Grid: 5 sparsity x 80 samples = 400 benign 8-node graphs
(~$4.2 at measured $0.0106/sample). Output feeds an upstream-compatible merged
dataset.json for gen_training_dataset.py --type unsuper.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BG_PI = REPO / "BlindGuard" / "PI"
MMLU_DIR = REPO / "G-safeguard" / "PI" / "datasets" / "MMLU"
sys.path.insert(0, str(BG_PI))
sys.path.insert(0, str(REPO / "experiments" / "baseline_repro"))

import run_pi_generation as rpg  # reuse patched invoke, cost, RPDExhausted

SPARSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]
SAMPLES_PER = 80


async def amain(args) -> None:
    import agents as bg_agents
    import gen_graph as gg
    from gen_mmlu import gen_mmlu_datasets

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    usage_path = out_root / "usage.jsonl"
    bg_agents.allm_invoke = rpg.make_patched_invoke(usage_path)

    random.seed(args.seed)
    qa = gen_mmlu_datasets(str(MMLU_DIR), phase="dev")
    sem = asyncio.Semaphore(args.concurrency)
    n_per = min(SAMPLES_PER, args.max_samples) if args.max_samples else SAMPLES_PER

    try:
        for sp in SPARSITIES:
            await rpg.gen_config(bg_agents, gg, qa, sp, 0, n_per, args, out_root, sem)
    except rpg.RPDExhausted:
        print("[halt] daily quota reached; rerun to top up.")

    print(f"benign generation: {rpg.USAGE_TOTALS['calls']} calls, "
          f"${rpg.running_cost():.2f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--estimate_cost_only", action="store_true")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output_dir", type=str,
                   default="logs_raw/baseline_repro/pi_mmlu_benign")
    p.add_argument("--model_type", type=str, default="gpt-4o-mini")
    p.add_argument("--num_nodes", type=int, default=8)
    p.add_argument("--num_dialogue_turns", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=6)
    args = p.parse_args()

    n = (min(SAMPLES_PER, args.max_samples) if args.max_samples else SAMPLES_PER) * len(SPARSITIES)
    calls = n * args.num_nodes * (1 + args.num_dialogue_turns)
    print(f"estimate: {n} benign samples, {calls} calls, "
          f"~${calls * (1441*0.15 + 194*0.60)/1e6:.2f}")
    if args.estimate_cost_only:
        return
    rpg.load_dotenv_quietly(REPO / ".env")
    import os
    if not os.getenv("OPENAI" + "_API_KEY"):
        sys.exit("no api key")
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
