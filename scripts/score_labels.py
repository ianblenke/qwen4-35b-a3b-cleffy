#!/usr/bin/env python3
"""Score a label.py output file (a teacher's probabilities) against the gold in a records file.
usage: score_labels.py RECORDS_JSONL LABELS_JSONL [OUT_JSON]"""
import json, sys, os

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from unseen_metrics import unseen_metrics

recs = {}
for line in open(sys.argv[1]):
    r = json.loads(line); recs[r["id"]] = r
rows = []
for line in open(sys.argv[2]):
    p = json.loads(line); r = recs[p["id"]]
    for qid, probs in p["probs"].items():
        rows.append({"source": r["source"], "probs": probs, "gold": r["gold"][qid]})
res = unseen_metrics(rows)
for k, v in res.items():
    print(k, v)
if len(sys.argv) > 3:
    json.dump(res, open(sys.argv[3], "w"), indent=1)
