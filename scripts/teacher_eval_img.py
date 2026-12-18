#!/usr/bin/env python3
"""Score a Clef release (the teacher) on the v2 image evaluation sets (build_v2.py: eval-v2img), keeping probabilities.

usage: teacher_eval_img.py MODEL_DIR EVAL_DIR IMAGE_ROOT OUT_DIR [--tasks ui,visual,ag_news_img,...] [--limit N] [--batch 8]
Same metrics as teacher_eval.py. The release's own encoder and processor read the images (PIL images in record["images"]).
"""
import argparse, json, os, sys, time
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
from teacher_eval import metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("eval"); ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--tasks", default="ui,visual,ag_news_img,banking77_img,clinc150_img,emotion_img")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sys.path.insert(0, a.model)
    from joint_schema_model import collate_records, encode_record, load_release_model
    os.makedirs(a.out, exist_ok=True)
    # Clef-2 (a 35B backbone) does not fit a 96 GB card with its n-gram table: CLEF_OFFLOAD_NGRAM=1 keeps that table on the CPU
    kw = {"offload_ngram_to_cpu": True} if os.environ.get("CLEF_OFFLOAD_NGRAM") else {}
    model, processor = load_release_model(a.model, device=a.device, **kw)
    tok = processor.tokenizer
    summary = {"model": a.model}
    for task in a.tasks.split(","):
        items = [json.loads(l) for l in open(f"{a.eval}/{task}.jsonl")]
        if a.limit:
            items = items[: a.limit]
        rows, t0 = [], time.time()
        with open(f"{a.out}/{task}.jsonl", "w") as f, torch.inference_mode():
            for s in range(0, len(items), a.batch):
                chunk = items[s:s + a.batch]
                recs = []
                for it in chunk:
                    r = json.loads(json.dumps(it["record"]))
                    r["images"] = [Image.open(os.path.join(a.root, p)).convert("RGB") for p in r["images"]]
                    recs.append(r)
                enc = [encode_record(tok, r, processor=processor) for r in recs]
                logits = model(collate_records(enc, tok.pad_token_id, torch.device(a.device)))
                for it, e, lg in zip(chunk, enc, logits):
                    probs = dict(zip(e.questions[0].option_ids, lg[0].float().softmax(-1).tolist()))
                    pred = max(probs, key=probs.get)
                    crit = it["record"]["questions"]["label"]["criteria"]
                    row = {"id": it["id"], "label": it["label"], "pred": pred, "label_desc": crit[it["label"]], "pred_desc": crit[pred],
                           "probs": {k: round(v, 6) for k, v in probs.items()}}
                    rows.append(row); f.write(json.dumps(row) + "\n")
                print(f"{task} {len(rows)}/{len(items)} {time.time() - t0:.0f} s", flush=True)
        summary[task] = metrics(rows)
        print(task, json.dumps(summary[task]), flush=True)
        json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
