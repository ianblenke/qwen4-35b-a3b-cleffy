"""analyse.py REPO OUT_DIR SUITE_DIR NAME...: v4 trial results. Paired tests are per question, exact sign test. Run with the kit's Python (work/v4/kitenv)."""
import collections, copy, json, math, sys, tempfile
from pathlib import Path
from decision_index.suite.io import Suite, dumps
from decision_index.pipeline import score_run
from decision_index.scoring import index02
R, O, SD, N = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
T = R / "work/v4/trial"; rd = lambda p: [json.loads(l) for l in open(p)]
S = Suite(SD, "0.3"); rows = {r["_evaluation"]["run_id"]: r for r in S.rows(apply_exclusions=True)}
def sign(a, b):
    n, k = a + b, min(a, b); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
# right[set][model][(id, question)] = (correct?, confidence)
right = collections.defaultdict(lambda: collections.defaultdict(dict))
gold = {r["id"]: r for p in (T / "broad-heldout.jsonl", R / "work/v2/unseen.jsonl") for r in rd(p)}
for m in N:
    for r in rd(O / m / "index.jsonl"):
        for q, e in rows[r["id"]]["expected"].items():
            p = r["probs"].get(q); e = str(e).lower() if isinstance(e, bool) else e
            if p and isinstance(e, (str, int)) and str(e) in p: right["index"][m][r["id"], q] = (max(p, key=p.get) == str(e), max(p.values()))
    for s in ("heldout", "unseen"):
        for r in rd(O / m / f"{s}.jsonl"):
            g = gold[r["id"]]; name = "heldout" if s == "heldout" else g["source"].split("/")[0]
            for q, p in r["probs"].items():
                t = g["gold"][q]
                if max(t.values()) >= .99 or name == "localllama": right[name][m][r["id"], q] = (max(p, key=p.get) == max(t, key=t.get), max(p.values()))
    for t in ("ag_news", "banking77", "clinc150", "emotion"):
        f = O / m / f"{t}.jsonl"
        for r in rd(f) if f.exists() else []: right[t][m][r["id"], ""] = (r["pred"] == r["label"], max(r["probs"].values()))
right["index+heldout"] = {m: {**right["index"][m], **right["heldout"][m]} for m in N}
def ece(v):
    b = collections.defaultdict(list); [b[min(int(c * 15), 14)].append((c, o)) for o, c in v]; return sum(abs(sum(c for c, _ in x) - sum(o for _, o in x)) for x in b.values()) / len(v)
print(f"{'questions right % / calibration error':34s}" + "".join(f"{m:>18s}" for m in N))
for s, d in right.items(): print(f"  {s:18s} n {max(len(d[m]) for m in N if m in d):6d}  " + "".join(f"{100 * sum(o for o, _ in d[m].values()) / len(d[m]):10.1f} / {ece(list(d[m].values())):.3f}" if d.get(m) else f"{'-':>18s}" for m in N))
print("\npaired, same questions")
for s, d in right.items():
    for i, a in enumerate(N):
        for b in N[i + 1:]:
            k = set(d.get(a, ())) & set(d.get(b, ()))
            if k: x = sum(d[a][j][0] and not d[b][j][0] for j in k); y = sum(d[b][j][0] and not d[a][j][0] for j in k); print(f"  {s:18s} only {a} right {x:5d} | only {b} right {y:5d} | net {b} {100 * (y - x) / len(k):+5.1f} points | p = {sign(x, y):.2g}")
# the kit's own index on the sample (HLE and BRIGHT are not in it; the areas keep the kit's weights)
FULL = copy.deepcopy(index02.spec("0.3")); W = index02.area_weights(FULL); P = {r["_evaluation"]["catalog_id"] for r in rows.values()}
def spec(edition="0.3"):
    t = copy.deepcopy(FULL)
    for a in t["areas"]: a["benchmarks"] = [n for n in a["benchmarks"] if n in P]
    t["areas"] = [a for a in t["areas"] if a["benchmarks"]]; t["not_in_index"] = []; return t
index02.spec = spec; index02.area_weights = lambda s: {a["id"]: W[a["id"]] for a in s["areas"]}
def answer(q, p):
    if q["type"] == "noul": return {"type": "noul", "noul": p["true"]}
    if q["type"] == "score": return {"type": "score", "score": sum(int(k) * v for k, v in p.items()), "probabilities": p, "legend": {str(i): c for i, c in enumerate(q["criteria"])}}
    s = sorted(p.values()); return {"type": "choice", "choice": max(p, key=p.get), "probabilities": p, "confidence": s[-1] - (s[-2] if len(s) > 1 else 0)}
res = {}
with tempfile.TemporaryDirectory() as td:
    for m in N:
        got = {r["id"]: r["probs"] for r in rd(O / m / "index.jsonl")}; f = Path(td) / f"{m}.jsonl"
        with open(f, "w") as h:
            for i, r in rows.items():
                e = r["_evaluation"]; b = {"run_id": i, **{k: e.get(k) for k in ("catalog_id", "dataset", "group_id", "track", "source_path", "payload_sha256", "proxy_tokens", "benchmark_origin")}, "engine": "torch", "raw_output": None, "total_wall_ms": 1.0, "model_request_wall_ms": 1.0}
                h.write(dumps({**b, "status": "ok", "response": {"model": m, "answers": {q: answer(r["questions"][q], p) for q, p in got[i].items()}, "usage": {"input_tokens": 0, "output_tokens": 0}}} if i in got else {**b, "status": "unsupported"}) + "\n")
        res[m] = score_run(S, f, m, Path(td) / m)
print(f"\n{'Decision Index sample':24s}" + "".join(f"{m:>12s}" for m in N)); print(f"{'INDEX (no HLE, BRIGHT)':24s}" + "".join(f"{res[m]['decision_index']:12.1f}" for m in N))
for j, a in enumerate(res[N[0]]["areas"]): print(f"{a['id'][:22]:24s}" + "".join(f"{100 * (res[m]['areas'][j]['skill'] or 0):12.1f}" for m in N))
names = {r["_evaluation"]["catalog_id"]: r["_evaluation"]["dataset"] for r in rows.values()}
for b in sorted(res[N[0]]["index_benchmarks"], key=int): print(f"  {names.get(int(b), b)[:22]:22s}" + "".join(f"{100 * (res[m]['index_benchmarks'][b]['raw'] or 0):12.1f}" for m in N))
