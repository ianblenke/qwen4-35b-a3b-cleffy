#!/usr/bin/env python3
"""Score any /v1/systemone server on the same sets as teacher_eval.py and label.py, and (optionally) on a Decision Index rows file.
usage: eval_http.py URL OUT_DIR [--limit N] [--workers 4] [--rows sample.jsonl]
Reads eval-v2/<task>.jsonl and unseen.jsonl from the current folder. Resumable: answered ids are skipped. Public data only."""
import argparse, json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
TASKS = ("ag_news", "banking77", "clinc150", "emotion")

def post(url, body, timeout=600):
    r = urllib.request.Request(url.rstrip("/") + "/v1/systemone", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f: return json.load(f)

def dist(q, a):
    """answer -> {option id: probability} with the ids of the gold files (noul true/false, score "0".."n-1", choice keys)"""
    if q["type"] == "noul":
        p = a["noul"] if not isinstance(a["noul"], dict) else a["noul"]["probability"]
        return {"true": float(p), "false": 1 - float(p)}
    p = a["probabilities"]
    if q["type"] == "score":
        v = list(p.values()) if isinstance(p, dict) else list(p); keys = list(p) if isinstance(p, dict) else [str(i) for i in range(len(v))]
        if set(keys) != {str(i) for i in range(len(q["criteria"]))}: keys = [str(i) for i in range(len(v))]
        assert len(v) == len(q["criteria"]), (len(v), len(q["criteria"])); return {k: float(x) for k, x in zip(keys, v)}
    assert set(p) == set(map(str, q["criteria"])), "options differ"; return {k: float(x) for k, x in p.items()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--rows")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); errors = 0
    def ask(rec):
        for t in range(3):
            try:
                t0 = time.time(); r = post(a.url, {"model": "m", "state": rec["state"], "questions": rec["questions"]}); return r["answers"], round((time.time() - t0) * 1000, 1)
            except urllib.error.HTTPError as e:
                msg = f"HTTP {e.code} {e.read()[:300].decode(errors='replace')}"
                if e.code < 500: return msg, 0
            except Exception as e: msg = repr(e)[:300]
            time.sleep(1 + t)
        return msg, 0
    def run(items, path, rec_of, row_of):
        nonlocal errors
        done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set(); todo = [i for i in items if (i.get("key") or i["id"]) not in done]; todo = todo[:a.limit] if a.limit else todo; t0 = time.time()
        with open(path, "a") as f, ThreadPoolExecutor(a.workers) as ex:
            for n, (it, (ans, ms)) in enumerate(zip(todo, ex.map(lambda i: ask(rec_of(i)), todo)), 1):
                if isinstance(ans, str): errors += 1; errors <= 5 and print("ERROR", os.path.basename(path), ans, flush=True); continue
                try: f.write(json.dumps(row_of(it, ans, ms)) + "\n")
                except Exception as e: errors += 1; errors <= 5 and print("ERROR", os.path.basename(path), repr(e)[:300], json.dumps(ans)[:300], flush=True)
        print(f"=== {os.path.basename(path)} {len(todo)} asked in {time.time() - t0:.0f} s, errors so far {errors}", flush=True)
    for task in TASKS:
        items = [json.loads(l) for l in open(f"eval-v2/{task}.jsonl")]
        for i in items: i["key"] = f"{i['id']}|{i['variant']}"
        def row(it, ans, ms):
            q = it["record"]["questions"]["label"]; p = dist(q, ans["label"]); pred = max(p, key=p.get); c = q["criteria"]
            return {"id": it["key"], "variant": it["variant"], "label": it["label"], "pred": pred, "label_desc": c[it["label"]], "pred_desc": c[pred], "probs": {k: round(v, 6) for k, v in p.items()}, "ms": ms}
        run(items, f"{a.out}/{task}.jsonl", lambda i: i["record"], row)
    recs = [json.loads(l) for l in open("unseen.jsonl")]
    run(recs, f"{a.out}/unseen.jsonl", lambda i: i["record"], lambda it, ans, ms: {"id": it["id"], "probs": {k: {o: round(v, 5) for o, v in dist(q, ans[k]).items()} for k, q in it["record"]["questions"].items()}, "ms": ms})
    if a.rows:
        rows = [json.loads(l) for l in open(a.rows)]
        for r in rows: r["key"] = r["_evaluation"]["run_id"]
        run(rows, f"{a.out}/index.jsonl", lambda i: i, lambda it, ans, ms: {"id": it["key"], "answers": ans, "ms": ms})
    print("EVAL-DONE errors", errors, flush=True)
if __name__ == "__main__": main()
