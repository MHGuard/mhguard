#!/usr/bin/env python
"""dataset_counts.json for the report pack from a label dataset: units and tasks per partition|condition, attackers per unit, actors per unit."""
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import labels as LB
ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
L = LB.LabelDataset.from_json(Path(a.labels)); units = Counter(); tasks = defaultdict(set); att = Counter(); actors = Counter()
for u in L.units:
    m = re.match(r"^P\d+_(D_\w+?)__task(\d+)_b(\d+)__(\w+)$", u); part = m.group(1); cond = L.condition(u); key = f"{part}|{cond}"
    units[key] += 1; tasks[key].add(int(m.group(2))); ul = L.units[u]; actors[len(ul.actor_ids)] += 1
    att[sum(1 for a_ in ul.actor_ids if ul.direct_label_by_actor.get(a_))] += 1
out = {"source": a.labels, "units_by_partition_condition": dict(sorted(units.items())), "n_tasks_by_partition_condition": {k: len(v) for k, v in sorted(tasks.items())}, "total_units": len(L.units),
       "attackers_per_unit": {str(k): v for k, v in sorted(att.items())}, "actors_per_unit": {str(k): v for k, v in sorted(actors.items())}}
Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out["units_by_partition_condition"]))
