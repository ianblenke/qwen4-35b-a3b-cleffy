#!/usr/bin/env python3
"""score.py OUT_DIR NAME...: the tables of results/clef2.md for each OUT_DIR/NAME, with the same metric code."""
import json, os, sys
from collections import defaultdict
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
import types; sys.modules.setdefault("torch", types.ModuleType("torch"))   # teacher_eval imports torch only for the model
from teacher_eval import metrics
from unseen_metrics import unseen_metrics
gold = {r["id"]: r for r in map(json.loads, open(sys.argv[1] + "/../unseen.jsonl" if os.path.exists(sys.argv[1] + "/../unseen.jsonl") else os.path.join(R, "../work/v2/unseen.jsonl")))}
out = {}
for name in sys.argv[2:]:
    d = f"{sys.argv[1]}/{name}"; o = out[name] = {}
    for t in ("ag_news", "banking77", "clinc150", "emotion"):
        rows = [json.loads(l) for l in open(f"{d}/{t}.jsonl")]
        for v in ("canonical", "aliased"):
            rv = [r for r in rows if r["variant"] == v]
            if rv: o[f"{t}/{v}"] = metrics(rv)
    rows = [{"source": gold[r["id"]]["source"], "probs": p, "gold": gold[r["id"]]["gold"][q]} for r in map(json.loads, open(f"{d}/unseen.jsonl")) for q, p in r["probs"].items()]
    m = unseen_metrics(rows); o["unseen"] = {k: v for k, v in m.items()}
json.dump(out, open(f"{sys.argv[1]}/summary.json", "w"), indent=1)
for name, o in out.items():
    print("\n" + name)
    for k, v in o.items():
        if k != "unseen": print(f"  {k:22s} n {v['n']:4d} acc {100 * v['accuracy']:5.1f} ece {v['ece']:.3f}")
    for k, v in o["unseen"].items():
        if k.endswith("ALL"): print(f"  {k:22s} n {v['n']:4d} acc {100 * v['accuracy']:5.1f} ece {v['ece']:.3f}")
