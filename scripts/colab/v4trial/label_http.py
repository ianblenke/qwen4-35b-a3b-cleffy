#!/usr/bin/env python3
"""label_http.py URL RECORDS_JSONL OUT_JSONL [--workers 8]: a /v1/systemone server's probabilities for training records, in the label file format of
label.py ({"id", "probs": {question: {option: p}}}). Resumable. Prints the teacher's accuracy against the known answers."""
import argparse, json, os, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from eval_http import dist, post
ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("records"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
recs = [r for r in map(json.loads, open(a.records)) if r["id"].startswith("broad-")]; done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set(); todo = [r for r in recs if r["id"] not in done]
def ask(r):
    err = ""
    for t in range(3):
        try:
            ans = post(a.url, {"model": "m", "state": r["record"]["state"], "questions": r["record"]["questions"]})["answers"]
            return {"id": r["id"], "probs": {k: {o: round(v, 5) for o, v in dist(q, ans[k]).items()} for k, q in r["record"]["questions"].items()}}
        except Exception as e: err = f"{r['id']} {e!r} {getattr(e, 'read', lambda: b'')()[:200]}"; time.sleep(1 + t)
    return err
t0, bad = time.time(), 0
with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
    for i, x in enumerate(ex.map(ask, todo), 1):
        if isinstance(x, str): bad += 1; bad <= 5 and print("LABEL-ERROR", x[:400], flush=True)
        else: f.write(json.dumps(x) + "\n")
        if i % 2000 == 0: f.flush(); print(f"=== labelled {i} of {len(todo)} in {time.time() - t0:.0f} s, errors {bad}", flush=True)
gold = {r["id"]: r for r in recs}; hit = defaultdict(lambda: [0, 0])
for l in open(a.out):
    r = json.loads(l)
    for q, p in r["probs"].items():
        g = gold[r["id"]]["gold"][q]
        if max(g.values()) >= .99: k = gold[r["id"]]["record"]["questions"][q]["type"]; hit[k][0] += max(p, key=p.get) == max(g, key=g.get); hit[k][1] += 1
print("LABEL-DONE", len(recs), "records, errors", bad, "| agrees with known answers:", {k: f"{100 * x / n:.1f}% of {n}" for k, (x, n) in hit.items()}, flush=True)
