#!/usr/bin/env python3
"""Broad gold-labelled training records from tasksource/tasksource-jev-typed-decisions (config `default`), for the v4 trial.

usage: build_broad.py SRC_DIR OUT_DIR --avoid FILE... [--n 30000] [--holdout-sources 40] [--seed 4]
SRC_DIR holds data/train-*.parquet. FILE... are test sets (jsonl or jsonl.gz) whose texts must not appear in training.

Rows sharing (group_id, state) become one multi-question record. Kept: license_use "commercial" only; not the procedural set (already in the
v1 records), not a source that one of our test sets is built from, not labels written by a closed model. Every source gets the same cap, so
breadth, not size, decides the mix. Whole sources are held out as a test of question kinds never trained on.
Writes broad.jsonl, broad-heldout.jsonl (build_train.py record format) and stats.json.
"""
import argparse, collections, glob, gzip, json, os, random, re, zlib
import pyarrow.compute as pc
import pyarrow.parquet as pq

SKIP = re.compile(r"procedural-typed|banking77|clinc_oos|ag_news|^emotion|dair|esci|hover|ragtruth|contract_?nli|anli|hellaswag|winogrande|gsm8k|mmlu|gpqa|bbh|bigbench|vast|"
                  r"xcsr|isarcasm|finentity|nli4ct|cruxeval|cladder|humicroedit|acos|sata|musr|UltraFeedback|LocalLLaMA", re.I)
HOLD_NO = re.compile(r"^(multilingual|xc|babi|recast|robust_nli|maud|multidogo)", re.I)   # families with near-twins: never held out
WORD = re.compile(r"\w+")
def family(s): return re.match(r"[a-z]*", s.lower()).group() or s   # dynasent/r1_votes and dynasent/r2_votes, HelpSteer and HelpSteer3


def opener(p): return gzip.open(p, "rt") if p.endswith(".gz") else open(p)
def grams(s, n=13):
    w = WORD.findall(s.lower()); return {zlib.crc32(" ".join(w[i:i + n]).encode()) for i in range(len(w) - n + 1)}


def texts(x):
    if isinstance(x, str): yield x
    elif isinstance(x, dict):
        for v in x.values(): yield from texts(v)
    elif isinstance(x, list):
        for v in x: yield from texts(v)


def question(row, rng):
    """(question, gold) in the Clef record format, or None if the row is unusable."""
    k, o, t = row["kind"], row["options"], [float(x) for x in row["target"]]
    if k == "noul": return {"type": "noul", "instructions": row["question"]}, {"true": t[0], "false": 1 - t[0]}
    if len(o) < 2 or len(o) != len(t) or abs(sum(t) - 1) > .02 or len(set(o)) != len(o): return None
    if k == "score": return {"type": "score", "instructions": row["question"], "criteria": o}, {str(i): x for i, x in enumerate(t)}
    slug = [re.sub(r"[^0-9a-zA-Z]+", "_", x).strip("_").lower()[:48] for x in o]
    if all(slug) and len(set(slug)) == len(o) and max(map(len, o)) <= 40 and rng.random() < .5: keys = slug
    elif len(o) <= 26 and rng.random() < .6: keys = [chr(65 + i) for i in range(len(o))]
    else: keys = [f"option_{i:02d}" for i in range(len(o))]
    return {"type": "choice", "instructions": row["question"], "criteria": dict(zip(keys, o))}, dict(zip(keys, t))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--avoid", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=30000); ap.add_argument("--holdout-sources", type=int, default=40); ap.add_argument("--holdout-each", type=int, default=50)
    ap.add_argument("--max-chars", type=int, default=24000); ap.add_argument("--seed", type=int, default=4); a = ap.parse_args()
    rng = random.Random(a.seed); bad = set()
    for p in a.avoid:
        for l in opener(p):
            r = json.loads(l)
            for s in texts(r.get("state") or r.get("record", {}).get("state") or r): bad |= grams(s)
    cols = ["kind", "options", "target", "source", "license_use", "group_id", "question_id", "question", "state", "license"]
    pool = collections.defaultdict(list); why = collections.Counter(); lic = {}
    for f in sorted(glob.glob(a.src + "/data/train-*.parquet")):
        t = pq.read_table(f, columns=cols); t = t.filter(pc.equal(t["license_use"], "commercial")); cur = None; rows = []
        def flush():
            if rows: pool[rows[0]["source"]].append(list(rows))
        for r in t.to_pylist():
            if SKIP.search(r["source"]): why["source skipped"] += 1; continue
            key = (r["group_id"], r["state"])
            if key != cur: flush(); rows.clear(); cur = key
            rows.append(r); lic[r["source"]] = r["license"]
        flush()
    names = sorted(pool); rng.shuffle(names)
    fams = list(dict.fromkeys(family(s) for s in names if not HOLD_NO.search(s))); held = []   # whole families, so no near-twin of a test source is trained on
    for f in fams:
        m = [s for s in names if family(s) == f]
        if len(held) < a.holdout_sources and len(m) <= 4 and all(len(pool[s]) >= 60 for s in m): held += m
    train = [s for s in names if s not in held]
    for s in names: rng.shuffle(pool[s])
    def record(rows, s, i):
        qs, gold = {}, {}
        for j, r in enumerate(rows[:12]):
            q = question(r, rng)
            if q: qs[f"q{j}" if len(rows) > 1 else "answer"], gold[f"q{j}" if len(rows) > 1 else "answer"] = q
        if not qs: why["no usable question"] += 1; return None
        st = rows[0]["state"]
        if len(st) > a.max_chars: why["too long"] += 1; return None
        if any(grams(x) & bad for x in [st] + [y for q in qs.values() for y in texts(q.get("criteria", ""))]): why["shares text with a test set"] += 1; return None
        return {"id": f"broad-{s}-{i}", "source": f"broad/{s}", "variant": "canonical", "weight": 1.0, "record": {"state": st, "questions": qs}, "gold": gold}
    # raise the per-source cap until the target is met
    lo = 1
    while sum(min(len(pool[s]), lo) for s in train) < a.n * 1.03 and lo < 20000: lo += 1
    def take(srcs, cap):
        out = []
        for s in srcs:
            k = 0
            for i, rows in enumerate(pool[s]):
                if k >= cap: break
                r = record(rows, s, i)
                if r: out.append(r); k += 1
        rng.shuffle(out); return out
    tr, ho = take(train, lo)[:a.n], take(held, a.holdout_each); os.makedirs(a.out, exist_ok=True)
    for n, rs in (("broad", tr), ("broad-heldout", ho)):
        with open(f"{a.out}/{n}.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    kinds = collections.Counter(q["type"] for r in tr for q in r["record"]["questions"].values())
    st = {"train_records": len(tr), "train_sources": len({r["source"] for r in tr}), "cap_per_source": lo, "questions": sum(kinds.values()), "kinds": kinds, "heldout_records": len(ho),
          "heldout_sources": sorted(held), "dropped": why, "licences": {s: lic[s] for s in names}}
    json.dump(st, open(a.out + "/stats.json", "w"), indent=1); print(json.dumps({k: v for k, v in st.items() if k != "licences"}, indent=1))


if __name__ == "__main__":
    main()
