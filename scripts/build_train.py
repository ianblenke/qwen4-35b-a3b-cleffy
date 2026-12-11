#!/usr/bin/env python3
"""Build the phase-1 training records (Clef record format) from the pinned public sources.

usage: build_train.py DATA_DIR OUT_JSONL [--seed 1234] [--procedural 60000]

DATA_DIR holds the downloads made by dl_data.sh (procedural/, n4ze3m/, helmo/, banking77/, clinc/).
Each output line: {"id", "source", "variant", "weight", "record": {"state", "questions"}, "gold": {qid: {option: p}}}.
Option ids in "gold" are the ids the Clef encoder uses (question_options): choice keys, score levels "0".."n-1",
noul "true"/"false". Teacher probabilities are added later by label.py; gold is kept for the cross-entropy term.

Variants:
  canonical  the source record as given (instructions for Banking77/CLINC150 vary over a few paraphrases)
  aliased    choice options renamed to shuffled neutral ids, the name moved into the description,
             and multi-question records get a shuffled question order
"""
import argparse, glob, json, math, random
from collections import Counter, defaultdict

import pandas as pd

BANKING_INSTR = ["Which banking request does this customer message make?",
                 "What does the customer want help with?",
                 "Classify the customer's banking request.",
                 "Which support topic does this message belong to?"]
CLINC_INSTR = ["Which intent does this user utterance express? Choose the out-of-scope option if none of the listed intents applies.",
               "What is the user asking the assistant to do? If no listed intent fits, choose out of scope.",
               "Classify the user's request into one intent, or out of scope if none applies."]
OOS_DESC = "out of scope: none of the listed intents applies"


def J(x):
    return json.loads(x) if isinstance(x, str) else x


def readable(name):
    return OOS_DESC if name == "oos" else name.replace("_", " ")


def onehot(keys, hot):
    return {k: float(k == hot) for k in keys}


def option_keys(q):
    if q["type"] == "noul":
        return ["true", "false"]
    if q["type"] == "choice":
        return sorted(str(k) for k in q["criteria"])
    return [str(i) for i in range(len(q["criteria"]))]


def score_from_moments(n, mean, var):
    """Discretised normal over levels 0..n-1 (helmo stores score gold as mean and variance)."""
    var = max(float(var), 0.05)
    w = [math.exp(-((i - mean) ** 2) / (2 * var)) for i in range(n)]
    s = sum(w)
    return {str(i): x / s for i, x in enumerate(w)}


def check(rec):
    for qid, q in rec["record"]["questions"].items():
        g = rec["gold"].get(qid)
        if g is None:
            continue
        keys = option_keys(q)
        assert sorted(g) == sorted(keys), (rec["id"], qid, sorted(g)[:5], keys[:5])
        assert abs(sum(g.values()) - 1) < 1e-3, (rec["id"], qid, sum(g.values()))
    return rec


def alias(rec, rng):
    """Aliased copy: neutral shuffled ids for choice options with 3+ options, shuffled question order."""
    qs, gold = rec["record"]["questions"], rec["gold"]
    order = list(qs)
    rng.shuffle(order)
    new_q, new_g = {}, {}
    for qid in order:
        q, g = qs[qid], gold.get(qid)
        if q["type"] == "choice" and len(q["criteria"]) >= 3:
            names = list(q["criteria"])
            shuffled = names[:]
            rng.shuffle(shuffled)
            m = {n: f"opt_{i:03d}" for i, n in enumerate(shuffled)}
            crit = {}
            for n in names:
                d = q["criteria"][n]
                crit[m[n]] = readable(n) if d is None or d == readable(n) else f"{readable(n)}: {d}"
            q = dict(q, criteria=crit)
            if g is not None:
                g = {m[k]: v for k, v in g.items()}
        new_q[qid] = q
        if g is not None:
            new_g[qid] = g
    return check(dict(rec, id=rec["id"] + "-a", variant="aliased",
                      record=dict(rec["record"], questions=new_q), gold=new_g))


def procedural(d, n, rng):
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/procedural/all/train-*.parquet"))])
    by_task = defaultdict(list)
    for i, t in enumerate(df.task):
        by_task[t].append(i)
    per = n // len(by_task)
    pick = sorted(i for t in sorted(by_task) for i in rng.sample(by_task[t], per))
    for i in pick:
        r = df.iloc[i]
        qs, ans = J(r.questions), J(r.answers)
        gold = {}
        for qid, q in qs.items():
            a = ans[qid]
            if q["type"] == "noul":
                gold[qid] = {"true": float(a["noul"]), "false": 1 - float(a["noul"])}
            else:
                gold[qid] = {str(k): float(v) for k, v in a["probabilities"].items()}
        yield check({"id": f"proc-{r.id}", "source": f"procedural/{r.task}", "variant": "canonical", "weight": 1.0,
                     "record": {"state": r.state, "questions": qs}, "gold": gold})


def n4ze3m(d):
    df = pd.read_json(f"{d}/n4ze3m/data/train.jsonl", lines=True)
    for _, r in df.iterrows():
        qs, g0 = J(r.questions), J(r.gold)
        gold = {}
        for qid, q in qs.items():
            v = g0[qid]
            if q["type"] == "noul":
                gold[qid] = {"true": float(bool(v)), "false": float(not v)}
            else:
                gold[qid] = onehot(option_keys(q), str(v))
        yield check({"id": f"n4z-{r.state_id}", "source": "n4ze3m", "variant": "canonical", "weight": 1.0,
                     "record": {"state": r.state, "questions": qs}, "gold": gold})


def helmo(d):
    df = pd.read_json(f"{d}/helmo/synthetic_train.jsonl", lines=True)
    for i, r in df.iterrows():
        qs, g0 = J(r.questions), J(r.gold)
        q, v = qs["q1"], g0["q1"]
        if q["type"] == "noul":
            g = {"true": float(v["noul"]), "false": 1 - float(v["noul"])}
        elif q["type"] == "choice":
            g = {k: float(v["probabilities"].get(k, 0.0)) for k in option_keys(q)}
            s = sum(g.values())
            g = {k: x / s for k, x in g.items()}
        else:
            g = score_from_moments(len(q["criteria"]), float(v["mean"]), float(v["variance"]))
        yield check({"id": f"helmo-{i}", "source": "helmo", "variant": "canonical", "weight": 0.5,
                     "record": {"state": r.state, "questions": qs}, "gold": {"q1": g}})


def intents(name, path, text, label, instr, names, rng):
    df = pd.read_parquet(path)
    for i, r in df.iterrows():
        q = {"type": "choice", "instructions": rng.choice(instr), "criteria": {n: readable(n) for n in names}}
        yield check({"id": f"{name}-train-{i}", "source": name, "variant": "canonical", "weight": 1.0,
                     "record": {"state": r[text], "questions": {"intent": q}},
                     "gold": {"intent": onehot(option_keys(q), names[int(r[label])])}})


def label_names(path, field):
    """Label names in id order, from the Hugging Face features stored in the parquet metadata."""
    import pyarrow.parquet as pq
    return json.loads(pq.read_schema(path).metadata[b"huggingface"])["info"]["features"][field]["names"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--procedural", type=int, default=60000)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    bank_path = glob.glob(f"{a.data}/banking77/data/train-*.parquet")[0]
    clinc_path = glob.glob(f"{a.data}/clinc/plus/train-*.parquet")[0]
    bank, clinc = label_names(bank_path, "label"), label_names(clinc_path, "intent")
    assert len(bank) == 77 and len(clinc) == 151 and "oos" in clinc, (len(bank), len(clinc))
    # (source records, fraction that also gets an aliased copy)
    plan = [(list(procedural(a.data, a.procedural, rng)), 1 / 6),
            (list(n4ze3m(a.data)), 1.0),
            (list(helmo(a.data)), 0.0),
            (list(intents("banking77", bank_path, "text", "label",
                          BANKING_INSTR, bank, rng)), 1 / 3),
            (list(intents("clinc150", clinc_path, "text", "intent",
                          CLINC_INSTR, clinc, rng)), 1 / 3)]
    counts, ids = Counter(), set()
    with open(a.out, "w") as f:
        for recs, frac in plan:
            for rec in recs:
                out = [rec] + ([alias(rec, rng)] if rng.random() < frac else [])
                for r in out:
                    assert r["id"] not in ids, r["id"]
                    ids.add(r["id"])
                    counts[(r["source"].split("/")[0], r["variant"])] += 1
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for k, v in sorted(counts.items()):
        print(f"{k[0]:12s} {k[1]:9s} {v}")
    print("total", sum(counts.values()))


if __name__ == "__main__":
    main()
