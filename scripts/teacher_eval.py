#!/usr/bin/env python3
"""Score a Clef release (the teacher) on the phase-0 evaluation set, and keep its full probabilities.

usage: teacher_eval.py MODEL_DIR EVAL_DIR OUT_DIR [--device cuda] [--limit N] [--tasks a,b] [--batch 8]
MODEL_DIR is a Clef release snapshot (Cloudflare/clef or Cloudflare/clef-flash): its own joint_schema_model.py is used
unchanged for encoding and the model. Writes OUT_DIR/<task>.jsonl (per item: id, variant, label, option probabilities)
and OUT_DIR/summary.json (accuracy, macro-F1, mean confidence, ECE, Brier, NLL per task and variant).
"""
import argparse, json, math, os, sys, time
from collections import defaultdict

import torch


def metrics(rows):
    n = len(rows)
    acc = sum(r["pred"] == r["label"] for r in rows) / n
    conf = [r["probs"][r["pred"]] for r in rows]
    bins = defaultdict(list)
    for r, c in zip(rows, conf):
        bins[min(int(c * 15), 14)].append((c, r["pred"] == r["label"]))
    ece = sum(len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(o for _, o in b) / len(b)) for b in bins.values())
    brier = sum(sum((p - (k == r["label"])) ** 2 for k, p in r["probs"].items()) for r in rows) / n
    nll = -sum(math.log(max(r["probs"][r["label"]], 1e-12)) for r in rows) / n
    # F1 over label descriptions: option ids are shuffled per item in the aliased variant, descriptions are not
    labels = sorted({r["label_desc"] for r in rows} | {r["pred_desc"] for r in rows})
    f1s = []
    for lab in labels:
        tp = sum(r["pred_desc"] == lab and r["label_desc"] == lab for r in rows)
        fp = sum(r["pred_desc"] == lab and r["label_desc"] != lab for r in rows)
        fn = sum(r["pred_desc"] != lab and r["label_desc"] == lab for r in rows)
        if tp + fn:   # macro over gold labels present
            f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return {"n": n, "accuracy": round(acc, 4), "macro_f1": round(sum(f1s) / len(f1s), 4),
            "mean_confidence": round(sum(conf) / n, 4), "ece": round(ece, 4), "brier": round(brier, 4), "nll": round(nll, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("eval"); ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="items per task (both variants), 0 = all")
    ap.add_argument("--tasks", default="ag_news,banking77,clinc150,emotion")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    sys.path.insert(0, a.model)
    from joint_schema_model import collate_records, encode_record, load_release_model

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    # Clef-2 (a 35B backbone) does not fit a 96 GB card with its n-gram table: CLEF_OFFLOAD_NGRAM=1 keeps that table on the CPU
    kw = {"offload_ngram_to_cpu": True} if os.environ.get("CLEF_OFFLOAD_NGRAM") else {}
    model, processor = load_release_model(a.model, device=a.device, **kw)
    tok = processor.tokenizer
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    summary = {"model": a.model, "device": a.device}
    for task in a.tasks.split(","):
        items = [json.loads(l) for l in open(f"{a.eval}/{task}.jsonl")]
        if a.limit:
            keep = sorted({it["id"] for it in items})[: a.limit]
            items = [it for it in items if it["id"] in set(keep)]
        rows, t1 = [], time.time()
        with open(f"{a.out}/{task}.jsonl", "w") as f, torch.inference_mode():
            for s in range(0, len(items), a.batch):
                chunk = items[s:s + a.batch]
                enc = [encode_record(tok, it["record"]) for it in chunk]
                logits = model(collate_records(enc, tok.pad_token_id, torch.device(a.device)))
                for it, e, lg in zip(chunk, enc, logits):
                    probs = dict(zip(e.questions[0].option_ids, lg[0].float().softmax(-1).tolist()))
                    pred = max(probs, key=probs.get)
                    crit = it["record"]["questions"]["label"]["criteria"]
                    row = {"id": it["id"], "variant": it["variant"], "label": it["label"], "pred": pred,
                           "label_desc": crit[it["label"]], "pred_desc": crit[pred],
                           "probs": {k: round(v, 6) for k, v in probs.items()}, "tokens": len(e.input_ids)}
                    rows.append(row); f.write(json.dumps(row) + "\n")
                print(f"{task} {len(rows)}/{len(items)} {time.time() - t1:.0f} s", flush=True)
        summary[task] = {v: metrics([r for r in rows if r["variant"] == v]) for v in ("canonical", "aliased")}
        summary[task]["seconds"] = round(time.time() - t1, 1)
        print(task, json.dumps(summary[task]), flush=True)
        json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
