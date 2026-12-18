#!/usr/bin/env python3
"""Pick a stratified pilot of the phase-1 training records for a Clef-2 labelling run.

usage: pilot_ids.py RECORDS_JSONL_GZ OUT_IDS [--seed 7]
3,000 ids: 300 banking77, 400 clinc150 (all out-of-scope-gold records first up to 60), 300 n4ze3m, 200 helmo,
and 100 per procedural task (18 tasks). Public sources only.
"""
import argparse, gzip, json, random, collections

ap = argparse.ArgumentParser(); ap.add_argument("records"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
want = {"banking77": 300, "clinc150": 400, "n4ze3m": 300, "helmo": 200}
by = collections.defaultdict(list)
for line in gzip.open(a.records, "rt"):
    r = json.loads(line)
    s = r["source"]
    by[s].append(r["id"])
rng = random.Random(a.seed); pick = []
for s, ids in sorted(by.items()):
    k = want.get(s, 100 if s.startswith("procedural/") else 0)
    ids = sorted(ids); rng.shuffle(ids); pick += ids[:k]
open(a.out, "w").write("\n".join(sorted(pick)) + "\n")
print(len(pick), "ids")
