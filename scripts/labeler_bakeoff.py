#!/usr/bin/env python3
"""Score a candidate labeler (any OpenAI-compatible chat endpoint) on gold-labelled choice items.

usage: labeler_bakeoff.py EVAL_JSONL OUT_JSONL --url http://host:port/v1 --model NAME [--limit N] [--workers 4] [--seed 0]
EVAL_JSONL holds records in the phase-0 format (id, task, variant, record{state, questions{label{instructions, criteria}}}, label),
the same files `teacher_eval.py` reads. The options are shown to the model as letters in a shuffled order (a different shuffle per
item, fixed by --seed), and the answer is the first token. Probabilities are the softmax over the logprobs of the option letters
in the top-k of that token, so they are soft labels of the same kind the teachers give.
For an endpoint without logprobs use --samples N: each item is asked N times with a different option order (temperature 0), and the
probabilities are the vote shares, which also averages out letter-position bias. --extra adds JSON fields to the request body
(for example '{"thinking": {"type": "disabled"}}' to switch a reasoning model's thinking off).
Limits: at most 26 options per question (so AG News, Emotion and binary injection sets, not Banking77 or CLINC150); without --samples
the endpoint must return `top_logprobs` for the first generated token. Writes one JSON row per item and prints accuracy, macro-F1, ECE, Brier and NLL.
Nothing is sent anywhere except the endpoint you name; do not point this at a service you do not control with private data.
"""
import argparse, json, math, random, string, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

LETTERS = string.ascii_uppercase


def build_prompt(instructions, state, shuffled):
    opts = "\n".join(f"{LETTERS[i]}. {desc}" for i, (_, desc) in enumerate(shuffled))
    return (f"{instructions}\n\nText:\n{state}\n\nOptions:\n{opts}\n\n"
            "Answer with the letter of the single best option and nothing else.")


def letter_probs(top_logprobs, n):
    """top_logprobs: list of {token, logprob} for the first answer token. Returns {index: prob} over the n option letters."""
    best = {}
    for t in top_logprobs:
        tok = t["token"].strip().upper()
        if len(tok) == 1 and tok in LETTERS[:n]:
            i = LETTERS.index(tok)
            best[i] = best.get(i, 0.0) + math.exp(t["logprob"])
    tot = sum(best.values())
    return {i: v / tot for i, v in best.items()} if tot > 0 else {}


def post(url, key, body):
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def ask(a, prompt):
    """first-token top_logprobs"""
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1, "temperature": 0,
            "logprobs": True, "top_logprobs": a.topk, **a.extra}
    return post(a.url, a.key, body)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]


def ask_letter(a, prompt, n):
    """index of the option letter the model answers with, or None"""
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4, "temperature": 0, **a.extra}
    text = (post(a.url, a.key, body)["choices"][0]["message"].get("content") or "").strip().strip(".:)(*").upper()
    return LETTERS.index(text[0]) if text and text[0] in LETTERS[:n] and (len(text) == 1 or not text[1].isalpha()) else None


def score_item(it, a):
    crit = it["record"]["questions"]["label"]["criteria"]
    if len(crit) > len(LETTERS):
        raise SystemExit(f"{it['id']}: {len(crit)} options, the harness supports {len(LETTERS)}")
    instr, state = it["record"]["questions"]["label"]["instructions"], it["record"]["state"]
    if a.samples:
        votes = {k: 0 for k in crit}
        for s in range(a.samples):
            items = list(crit.items())
            random.Random(f"{a.seed}:{it['id']}:{it['variant']}:{s}").shuffle(items)
            i = ask_letter(a, build_prompt(instr, state, items), len(items))
            if i is not None:
                votes[items[i][0]] += 1
        tot = sum(votes.values())
        probs = {k: v / tot for k, v in votes.items()} if tot else votes
    else:
        items = list(crit.items())
        random.Random(f"{a.seed}:{it['id']}:{it['variant']}").shuffle(items)
        lp = letter_probs(ask(a, build_prompt(instr, state, items)), len(items))
        probs = {items[i][0]: lp.get(i, 0.0) for i in range(len(items))}
    covered = sum(probs.values())
    pred = max(probs, key=probs.get) if covered > 0 else None
    return {"id": it["id"], "variant": it["variant"], "label": it["label"], "pred": pred, "label_desc": crit[it["label"]],
            "pred_desc": crit[pred] if pred else None, "probs": {k: round(v, 6) for k, v in probs.items()}, "answered": covered > 0}


def metrics(rows):
    n = len(rows)
    ok = [r for r in rows if r["answered"]]
    acc = sum(r["pred"] == r["label"] for r in ok) / n          # unanswered counts as wrong
    conf = [r["probs"][r["pred"]] for r in ok]
    bins = {}
    for r, c in zip(ok, conf):
        bins.setdefault(min(int(c * 15), 14), []).append((c, r["pred"] == r["label"]))
    ece = sum(len(b) / len(ok) * abs(sum(c for c, _ in b) / len(b) - sum(o for _, o in b) / len(b)) for b in bins.values()) if ok else float("nan")
    brier = sum(sum((p - (k == r["label"])) ** 2 for k, p in r["probs"].items()) for r in ok) / len(ok) if ok else float("nan")
    nll = -sum(math.log(max(r["probs"][r["label"]], 1e-12)) for r in ok) / len(ok) if ok else float("nan")
    labs = sorted({r["label_desc"] for r in rows})
    f1s = []
    for lab in labs:
        tp = sum(r["pred_desc"] == lab and r["label_desc"] == lab for r in rows)
        fp = sum(r["pred_desc"] == lab and r["label_desc"] != lab for r in rows)
        fn = sum(r["pred_desc"] != lab and r["label_desc"] == lab for r in rows)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return {"n": n, "answered": len(ok), "accuracy": round(acc, 4), "macro_f1": round(sum(f1s) / len(f1s), 4),
            "ece": round(ece, 4), "brier": round(brier, 4), "nll": round(nll, 4)}


def self_test():
    # the letter mapping, shuffling and metrics on a fake endpoint, no network
    lp = letter_probs([{"token": " b", "logprob": math.log(0.6)}, {"token": "A", "logprob": math.log(0.3)}, {"token": "The", "logprob": -1}], 3)
    assert abs(lp[1] - 2 / 3) < 1e-9 and abs(lp[0] - 1 / 3) < 1e-9 and 2 not in lp
    assert letter_probs([{"token": "The", "logprob": -1}], 3) == {}
    crit = {"x": "Ex", "y": "Why", "z": "Zed"}
    a = random.Random("0:i1:canonical"); b = random.Random("0:i1:canonical")
    s1, s2 = list(crit.items()), list(crit.items()); a.shuffle(s1); b.shuffle(s2)
    assert s1 == s2
    rows = [{"label": "x", "pred": "x", "label_desc": "Ex", "pred_desc": "Ex", "probs": {"x": 0.9, "y": 0.1}, "answered": True},
            {"label": "y", "pred": None, "label_desc": "Why", "pred_desc": None, "probs": {"x": 0, "y": 0}, "answered": False}]
    m = metrics(rows)
    assert m["accuracy"] == 0.5 and m["answered"] == 1
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--url"); ap.add_argument("--model")
    ap.add_argument("--limit", type=int, default=0, help="distinct item ids (both variants), 0 = all")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seed", default="0")
    ap.add_argument("--topk", type=int, default=20); ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--samples", type=int, default=0, help="vote over N option orders instead of reading logprobs")
    ap.add_argument("--extra", default="{}", help="JSON object merged into the request body")
    ap.add_argument("--api-key-file", help="file holding a bearer key, read here and never printed")
    a = ap.parse_args()
    a.extra = json.loads(a.extra)
    a.key = open(a.api_key_file).read().strip() if a.api_key_file else None
    if a.self_test:
        return self_test()
    if not (a.eval and a.out and a.url and a.model):
        ap.error("EVAL_JSONL, OUT_JSONL, --url and --model are required")
    items = [json.loads(l) for l in open(a.eval)]
    if a.limit:
        keep = set(sorted({it["id"] for it in items})[: a.limit])
        items = [it for it in items if it["id"] in keep]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda it: score_item(it, a), items))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for v in sorted({r["variant"] for r in rows}):
        print(v, json.dumps(metrics([r for r in rows if r["variant"] == v])))


if __name__ == "__main__":
    sys.exit(main())
