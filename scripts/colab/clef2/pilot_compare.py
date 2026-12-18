#!/usr/bin/env python3
"""Compare Clef-2 pilot labels with the phase-1 teachers on the same records, per source.

usage: pilot_compare.py RECORDS_JSONL CLEF2_JSONL FLASH_JSONL CLEF_JSONL
Top-1 accuracy against one-hot gold, mean gold probability, and top-1 agreement between teachers.
"""
import json, sys, collections

rec_path, c2_path, fl_path, cl_path = sys.argv[1:5]
def load(p):
    d = {}
    for l in open(p):
        r = json.loads(l); d[r["id"]] = r["probs"]
    return d
c2, fl, cl = load(c2_path), load(fl_path), load(cl_path)
agg = collections.defaultdict(lambda: collections.Counter())
for l in open(rec_path):
    r = json.loads(l)
    if r["id"] not in c2: continue
    src = r["source"].split("/")[0] if not r["source"].startswith("procedural") else "procedural"
    for q, g in r["gold"].items():
        if max(g.values()) != 1.0: continue
        gold = max(g, key=g.get)
        for name, d in (("clef2", c2), ("flash", fl), ("clef", cl)):
            if r["id"] in d and q in d[r["id"]]:
                p = d[r["id"]][q]
                a = agg[(src, name)]
                a["n"] += 1; a["hit"] += max(p, key=p.get) == gold; a["pg"] += p.get(gold, 0)
        if r["id"] in fl and q in fl[r["id"]]:
            a = agg[(src, "agree")]; a["n"] += 1
            a["hit"] += max(c2[r["id"]][q], key=c2[r["id"]][q].get) == max(fl[r["id"]][q], key=fl[r["id"]][q].get)
print(f"{'source':12} {'teacher':7} {'n':>6} {'acc%':>6} {'p(gold)':>8}")
for (src, name), a in sorted(agg.items()):
    print(f"{src:12} {name:7} {a['n']:6d} {100*a['hit']/a['n']:6.1f} {a['pg']/a['n']:8.3f}")
