"""breakdown.py REPO OUT_DIR SUITE_DIR A B: where two models differ on the Decision Index sample, by benchmark; then the same comparison with every benchmark counted equally,
with an interval from resampling requests inside each benchmark (questions in one request are not independent)."""
import collections, json, random, sys
from pathlib import Path
from decision_index.suite.io import Suite
R, O, SD, a, b = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
rows = {r["_evaluation"]["run_id"]: r for r in Suite(SD, "0.3").rows(apply_exclusions=True)}; P = {m: {r["id"]: r["probs"] for r in map(json.loads, open(O / m / "index.jsonl"))} for m in (a, b)}
B = collections.defaultdict(dict); neg = collections.defaultdict(lambda: [0, 0, 0, 0])
for i, r in rows.items():
    if i not in P[a]: continue
    x = y = n = 0
    for q, e in r["expected"].items():
        e = str(e).lower() if isinstance(e, bool) else str(e); p = P[a][i].get(q); s = P[b][i].get(q)
        if p and e in p:
            u, v = max(p, key=p.get), max(s, key=s.get); x += u == e; y += v == e; n += 1
            if set(p) == {"yes", "no"}: t = neg[r["_evaluation"]["dataset"]]; t[0] += 1; t[1] += e == "yes"; t[2] += u == "yes"; t[3] += v == "yes"
    if n: B[r["_evaluation"]["dataset"]][i] = (x, y, n)
print(f"{'benchmark':28s}{'requests':>9s}{'questions':>10s}{a:>8s}{b:>8s}{'net questions':>15s}")
T = sorted(B.items(), key=lambda kv: sum(y - x for x, y, _ in kv[1].values()))
for k, v in T: n = sum(z for *_, z in v.values()); X = sum(x for x, *_ in v.values()); Y = sum(y for _, y, _ in v.values()); print(f"{k[:27]:28s}{len(v):9d}{n:10d}{100 * X / n:8.1f}{100 * Y / n:8.1f}{Y - X:+15d}")
rng = random.Random(0)
def eq(pick): return sum(sum(y - x for x, y, _ in s) / max(1, sum(n for *_, n in s)) for s in pick) / len(pick)
L = [list(v.values()) for v in B.values()]; bs = sorted(eq([rng.choices(l, k=len(l)) for l in L]) for _ in range(2000)); print(f"\nevery benchmark counted equally: {b} minus {a} = {100 * eq(L):+.2f} points, 95% interval {100 * bs[50]:+.2f} to {100 * bs[1949]:+.2f}  ({len(L)} benchmarks)")
Lx = [list(v.values()) for k, v in B.items() if k != "ToolRet"]; print(f"questions outside ToolRet: {sum(sum(y - x for x, y, _ in l) for l in Lx):+d} of {sum(sum(n for *_, n in l) for l in Lx)}")
# the amended main measure: index benchmarks and held-out sources together, each counted equally
H = {r["id"]: r for r in map(json.loads, open(R / "work/v4/trial/broad-heldout.jsonl"))}; Q = {m: {r["id"]: r["probs"] for r in map(json.loads, open(O / m / "heldout.jsonl"))} for m in (a, b)}; hs = collections.defaultdict(list)
for i, r in H.items():
    x = y = n = 0
    for q, g in r["gold"].items():
        if max(g.values()) >= .99: t = max(g, key=g.get); x += max(Q[a][i][q], key=Q[a][i][q].get) == t; y += max(Q[b][i][q], key=Q[b][i][q].get) == t; n += 1
    if n: hs[r["source"]].append((x, y, n))
for name, M in (("held-out sources", list(hs.values())), ("index benchmarks + held-out sources", L + list(hs.values()))):
    z = sorted(eq([rng.choices(l, k=len(l)) for l in M]) for _ in range(2000)); print(f"{name} counted equally: {b} minus {a} = {100 * eq(M):+.2f} points, 95% interval {100 * z[50]:+.2f} to {100 * z[1949]:+.2f}  ({len(M)} groups)")
print("yes/no questions: n, truly yes, says yes", a, b); [print(f"  {k[:27]:28s}", t) for k, t in neg.items() if t[0] > 150]
