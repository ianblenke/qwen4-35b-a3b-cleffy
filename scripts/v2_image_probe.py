#!/usr/bin/env python3
"""v2 phase 0: do the existing Clef teachers read an image? Same items as text and as a rendered picture of the text.

usage: v2_image_probe.py MODEL_DIR EVAL_DIR OUT_DIR [--task banking77] [--limit 40] [--device cpu] [--batch 4]
MODEL_DIR is a Clef release (Cloudflare/clef or Cloudflare/clef-flash). For each canonical item of the phase-0 evaluation
set the state is scored twice: as text (the normal record) and as an image of that text with an empty text state.
Agreement between the two, and accuracy of each against the gold label, say whether the teacher can label image records
(the v2 distillation plan) and how much reading a rendered state costs. Writes OUT_DIR/<task>.jsonl and OUT_DIR/summary.json.
Only public, licensed items are used (Banking77 CC BY 4.0). No training, no network.
"""
import argparse, json, os, sys, textwrap, time

import torch
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def render(text: str, width: int = 720, size: int = 22, margin: int = 24) -> Image.Image:
    font = ImageFont.truetype(FONT, size)
    lines = textwrap.wrap(text, width=48) or [""]
    h = margin * 2 + int(size * 1.4) * len(lines)
    img = Image.new("RGB", (width, h), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((margin, margin + int(size * 1.4) * i), line, fill="black", font=font)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("eval"); ap.add_argument("out")
    ap.add_argument("--task", default="banking77")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, a.model)
    from joint_schema_model import collate_records, encode_record, load_release_model

    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(f"{a.eval}/{a.task}.jsonl")]
    items = [it for it in items if it["variant"] == "canonical"][: a.limit]
    t0 = time.time()
    model, processor = load_release_model(a.model, device=a.device)
    tok = processor.tokenizer
    print(f"loaded in {time.time() - t0:.0f} s, {len(items)} items", flush=True)
    rows = []
    with open(f"{a.out}/{a.task}.jsonl", "w") as f, torch.inference_mode():
        for s in range(0, len(items), a.batch):
            chunk = items[s:s + a.batch]
            res = {}
            for mode in ("text", "image"):
                recs = []
                for it in chunk:
                    r = json.loads(json.dumps(it["record"]))
                    if mode == "image":
                        r["images"] = [render(r["state"])]
                        r["state"] = ""
                    recs.append(r)
                enc = [encode_record(tok, r, processor=processor) for r in recs]
                logits = model(collate_records(enc, tok.pad_token_id, torch.device(a.device)))
                res[mode] = [(dict(zip(e.questions[0].option_ids, lg[0].float().softmax(-1).tolist())), len(e.input_ids))
                             for e, lg in zip(enc, logits)]
            for k, it in enumerate(chunk):
                row = {"id": it["id"], "label": it["label"]}
                for mode in ("text", "image"):
                    probs, n = res[mode][k]
                    pred = max(probs, key=probs.get)
                    row[mode] = {"pred": pred, "conf": round(probs[pred], 4), "p_label": round(probs[it["label"]], 4), "tokens": n}
                rows.append(row); f.write(json.dumps(row) + "\n")
            print(f"{len(rows)}/{len(items)} {time.time() - t0:.0f} s", flush=True)
    n = len(rows)
    summary = {"model": a.model, "task": a.task, "n": n,
               "acc_text": sum(r["text"]["pred"] == r["label"] for r in rows) / n,
               "acc_image": sum(r["image"]["pred"] == r["label"] for r in rows) / n,
               "agree": sum(r["text"]["pred"] == r["image"]["pred"] for r in rows) / n,
               "mean_conf_text": sum(r["text"]["conf"] for r in rows) / n,
               "mean_conf_image": sum(r["image"]["conf"] for r in rows) / n,
               "mean_p_label_text": sum(r["text"]["p_label"] for r in rows) / n,
               "mean_p_label_image": sum(r["image"]["p_label"] for r in rows) / n,
               "mean_image_tokens_extra": sum(r["image"]["tokens"] - r["text"]["tokens"] for r in rows) / n}
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
