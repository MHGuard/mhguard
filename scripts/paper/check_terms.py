#!/usr/bin/env python
"""Scan a LaTeX file for (a) INTERNAL project vocabulary and (b) non-canonical variants of dictionary concepts (user rules 2-3, 2026-10-20).
Usage: check_terms.py --tex main.tex [--dict PAPER_TERM_DICTIONARY_20261020.json]   Prints line, matched variant -> canonical term."""
import argparse, json, re
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--tex", required=True); ap.add_argument("--dict", default=str(REPO / "scripts/paper/term_dictionary.json")); a = ap.parse_args()
D = json.loads(Path(a.dict).read_text()); lines = Path(a.tex).read_text().splitlines()
CANON = [e["canonical"] for e in D if len(e["canonical"]) > 2 and e["canonical"] != "—"]
hits = []
for e in D:
    for v in e["variants"]:
        if len(v) < 3 or v in ("K", "J", "z", "λ", "lambda", "score", "views", "bags", "unit", "block", "pack", "family", "flags", "graph", "run", "step", "turn", "case", "donor", "alarm", "flag", "decision", "recall", "aggregate", "latent", "canonical", "ladder", "relaunch", "intervention", "ablations", "energy"):
            continue   # too generic for a regex pass; reviewed by eye
        pat = re.compile(r"(?<![A-Za-z-])" + re.escape(v) + r"(?![A-Za-z-])", re.I if v[0].islower() else 0)
        for i, l in enumerate(lines, 1):
            if l.lstrip().startswith("%"): continue
            m = pat.search(l)
            if m and not any(cm.start() <= m.start() and m.end() <= cm.end() for c in CANON for cm in re.finditer(re.escape(c), l, re.I)):
                hits.append((i, v, e["canonical"], e["status"]))   # a variant inside any canonical term (e.g. 'scorer' in 'Mahalanobis scorer', 'attacker' in 'attacker count') is not a hit
seen = set()
for i, v, c, st in sorted(hits):
    if (i, v) in seen: continue
    seen.add((i, v)); print(f"L{i:4d} [{st:8s}] '{v}' -> {c}")
print(f"{len(seen)} occurrences on {len({i for i, _ in seen})} lines")
