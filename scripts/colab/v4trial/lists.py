"""lists.py TEST.jsonl OUT_DIR NAME...: the tool and checklist test. A list record counts as right only when every item in it is right, because one wrong tool is enough to spoil a request."""
import collections, json, random, sys
from pathlib import Path
rd = lambda p: [json.loads(l) for l in open(p)]
gold = {r["id"]: r for r in rd(sys.argv[1])}; O, N = Path(sys.argv[2]), sys.argv[3:]
YES = {"true": "false", "yes": "no", "call": "skip"}
def judge(r, p):
    """one record -> what kind it is, whether all of it is right, false and missed yes counts, whether every right item outranks every wrong one"""
    g = r["gold"]
    if set(g) != set(p): raise SystemExit(f"questions differ: {sorted(set(g) ^ set(p))[:5]}")
    if r["source"].endswith("-pick"):
        (q, t), = g.items(); want = max(t, key=t.get); text = str(r["record"]["questions"][q]["criteria"][want]).lower()
        return {"kind": "pick: none fits" if text.startswith("none") else "pick: one fits", "right": max(p[q], key=p[q].get) == want}
    y = {q: next(k for k in YES if set(t) == {k, YES[k]}) for q, t in g.items()}   # three wordings are in the test
    yes = [p[q][y[q]] for q, t in g.items() if t[y[q]] > .5]; no = [p[q][y[q]] for q, t in g.items() if t[y[q]] <= .5]
    fy, my = sum(x > .5 for x in no), sum(x <= .5 for x in yes)
    return {"kind": f"list: {('none', 'one')[len(yes)] if len(yes) < 2 else 'several'} right", "right": not fy and not my, "fy": fy, "no": len(no), "my": my, "yes": len(yes), **({"ranked": min(yes) > max(no)} if yes and no else {})}
J = {}
for m in N:
    a = {r["id"]: r["probs"] for r in rd(O / m / "lists.jsonl")}
    if set(a) != set(gold): raise SystemExit(f"{m}: {len(set(gold) - set(a))} records without an answer, {len(set(a) - set(gold))} unknown")
    J[m] = {i: judge(g, a[i]) for i, g in gold.items()}
F = J[N[0]]; pct = lambda x, n: f"{100 * x / n:.1f}" if n else "-"
def row(name, ids, f): print(f"  {name:28s} n {len(ids):5d}" + "".join(f"{f([J[m][i] for i in ids]):>10s}" for m in N))
share = lambda k: lambda v: pct(sum(x[k] for x in v), len(v)); rate = lambda k, n: lambda v: pct(sum(x[k] for x in v), sum(x[n] for x in v))
print(f"{'':39s}" + "".join(f"{m:>10s}" for m in N)); print("whole record right %")
lists = [i for i in gold if "fy" in F[i]]; picks = [i for i in gold if "fy" not in F[i]]
row("all lists", lists, share("right")); row("all picks", picks, share("right"))
for k in sorted({x["kind"] for x in F.values()}): row(k, [i for i in gold if F[i]["kind"] == k], share("right"))
for s in sorted({r["source"] for r in gold.values()}): row(s.split("/")[1], [i for i in gold if gold[i]["source"] == s], share("right"))
print("single items in lists"); row("false yes % of wrong items", lists, rate("fy", "no")); row("missed yes % of right items", lists, rate("my", "yes"))
row("right items ranked on top %", [i for i in lists if "ranked" in F[i]], share("ranked"))
print("paired, whole record right (95% interval from resampling records)"); rng = random.Random(0)
for i, a in enumerate(N):
    for b in N[i + 1:]:
        for n, ids in (("lists", lists), ("picks", picks)):
            d = [J[b][k]["right"] - J[a][k]["right"] for k in ids]; s = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(2000))
            print(f"  {n}: {b} minus {a} {100 * sum(d) / len(d):+.1f} ({100 * s[50]:+.1f} to {100 * s[1949]:+.1f}); only {a} right {d.count(-1)}, only {b} right {d.count(1)}")
