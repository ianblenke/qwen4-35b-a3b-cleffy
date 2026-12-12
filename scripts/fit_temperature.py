"""Fit a temperature per held-out source on probs.jsonl (train_head.py --save-probs) and report ECE/NLL/accuracy
before and after on eval-v2 and the unseen sets. Probabilities are rescaled as p^(1/T), renormalised.

usage: python fit_temperature.py probs.jsonl [out.json]
"""
import json, math, sys
from collections import defaultdict


def scale(probs, t):
    z = {k: math.log(max(v, 1e-12)) / t for k, v in probs.items()}
    m = max(z.values())
    e = {k: math.exp(v - m) for k, v in z.items()}
    s = sum(e.values())
    return {k: v / s for k, v in e.items()}


def label(r):
    return r["label"] if "label" in r else max(r["gold"], key=r["gold"].get)


def nll(rows, t):
    return sum(-math.log(max(scale(r["probs"], t)[label(r)], 1e-12)) for r in rows) / len(rows)


def fit(rows):
    ts = [0.4 + 0.05 * i for i in range(0, 53)]
    return min(ts, key=lambda t: nll(rows, t))


def stats(rows, t=1.0):
    n = len(rows)
    bins, acc, tot = defaultdict(list), 0, 0.0
    for r in rows:
        p = scale(r["probs"], t) if t != 1.0 else r["probs"]
        pred = max(p, key=p.get)
        ok = pred == label(r)
        acc += ok
        tot += -math.log(max(p[label(r)], 1e-12))
        bins[min(int(p[pred] * 15), 14)].append((p[pred], ok))
    ece = sum(len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(o for _, o in b) / len(b)) for b in bins.values())
    return {"n": n, "acc": round(100 * acc / n, 1), "ece": round(ece, 3), "nll": round(tot / n, 3)}


rows = [json.loads(l) for l in open(sys.argv[1])]
held = [r for r in rows if r["set"] == "heldout"]
by_src = defaultdict(list)
for r in held:
    by_src[r["source"].lower()].append(r)
T = {s: fit(rs) for s, rs in by_src.items() if len(rs) >= 90}
T["_all"] = fit(held)
print("temperatures (held-out, fitted on NLL):", {k: round(v, 2) for k, v in T.items()})
report = {"temperatures": T, "groups": {}}


def show(name, rs, t):
    b, a = stats(rs), stats(rs, t)
    report["groups"][name] = {"T": round(t, 2), "before": b, "after": a}
    print(f"{name:34s} T={t:4.2f}  acc {b['acc']:5.1f}  ece {b['ece']:.3f} -> {a['ece']:.3f}  nll {b['nll']:.3f} -> {a['nll']:.3f}  n={b['n']}")


for s, rs in sorted(by_src.items()):
    show(f"heldout/{s} (fit set)", rs, T.get(s, T["_all"]))
task_src = {"clinc150": "clinc150", "banking77": "banking77"}
for task in ["ag_news", "banking77", "clinc150", "emotion"]:
    for v in ("canonical", "aliased"):
        rs = [r for r in rows if r["set"] == "eval" and r["task"] == task and r["variant"] == v]
        show(f"eval/{task}/{v}", rs, T.get(task_src.get(task, ""), T["_all"]))
un = [r for r in rows if r["set"] == "unseen"]
for fam in ("localllama", "procedural"):
    rs = [r for r in un if r["source"].startswith(fam + "/")]
    show(f"unseen/{fam}/ALL", rs, T.get(fam, T["_all"]))
if len(sys.argv) > 2:
    json.dump(report, open(sys.argv[2], "w"), indent=1)
