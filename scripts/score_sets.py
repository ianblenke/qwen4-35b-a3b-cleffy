#!/usr/bin/env python3
"""Score one or more Cleffy weights on record files and keep every probability, loading the backbone once.

usage: score_sets.py QWEN4_DIR OUT_DIR --sets NAME=FILE... --weights NAME=DIR... [--budget 16384] [--limit N]
FILE is jsonl with {"id", "record": {"state", "questions"}}; an eval-v2 file (items with "label" and "variant") also works, and so does a
Decision Index rows file ("state", "questions", "_evaluation"). DIR holds head/ and lora/. Writes OUT_DIR/<weights>/<set>.jsonl in the format of
scripts/colab/bakeoff/eval_http.py, so score.py and compare.py there read them. Finished files are kept on a rerun.
"""
import argparse, json, multiprocessing, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(HERE), HERE]
_TOK = None


def reading_twice(base):
    """A CleffyModel whose backbone reads each request twice in a row; the head gets the hidden states of the second reading."""
    import torch

    class Twice(base):
        def forward(self, batch):
            ids, mask = batch["input_ids"], batch["attention_mask"]; n = mask.sum(1).tolist(); w = max(n)
            two = torch.full((len(n), 2 * w), int(ids[0, -1]), dtype=ids.dtype, device=ids.device); att = torch.zeros_like(two)
            for i, k in enumerate(n): two[i, :k] = ids[i, :k]; two[i, k:2 * k] = ids[i, :k]; att[i, :2 * k] = 1   # the padding value does not matter: it is masked
            h = self.backbone.model.language_model(input_ids=two, attention_mask=att, use_cache=False, return_dict=True).last_hidden_state
            second = h.new_zeros(len(n), w, h.shape[-1])
            for i, k in enumerate(n): second[i, :k] = h[i, k:2 * k]
            from cleffy.model import _RowCast
            t = next(self.head.parameters()).dtype
            return self.head(second.to(t), ids, mask, batch["records"], _RowCast(self.backbone.get_output_embeddings().weight, t))
    return Twice


def load_set(path, limit=0):
    out = []
    for l in open(path):
        r = json.loads(l)
        if "_evaluation" in r: r = {"id": r["_evaluation"]["run_id"], "record": {"state": r["state"], "questions": r["questions"]}}
        elif "label" in r and "variant" in r: r["id"] = f"{r['id']}|{r['variant']}"
        out.append(r)
    return out[:limit] if limit else out


def _enc(item):
    from cleffy.model import encode_record
    try: return encode_record(_TOK, item["record"])
    except ValueError: return None   # the questions alone are longer than the model's limit


def row(item, probs):
    if "label" not in item: return {"id": item["id"], "probs": {q: {o: round(v, 5) for o, v in p.items()} for q, p in probs.items()}}
    p, c = probs["label"], item["record"]["questions"]["label"]["criteria"]; pred = max(p, key=p.get)
    return {"id": item["id"], "variant": item["variant"], "label": item["label"], "pred": pred, "label_desc": c[item["label"]], "pred_desc": c[pred], "probs": {k: round(v, 6) for k, v in p.items()}}


def main():
    global _TOK
    ap = argparse.ArgumentParser(); ap.add_argument("qwen4"); ap.add_argument("out"); ap.add_argument("--sets", nargs="+", required=True); ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--twice", nargs="*", default=[], help="weights that read the whole request twice; the head sees the second reading (arXiv 2309.06275)")
    ap.add_argument("--only", nargs="*", default=[], help="WEIGHTS:SET,SET limits one set of weights to these sets")
    ap.add_argument("--budget", type=int, default=16384); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--lora-rank", type=int, default=256); ap.add_argument("--lora-from", type=int, default=25); a = ap.parse_args()
    from transformers import AutoTokenizer
    _TOK = tok = AutoTokenizer.from_pretrained(os.path.join(a.qwen4, "tokenizer-compat"))
    sets = {n: load_set(p, a.limit) for n, p in (s.split("=", 1) for s in a.sets)}
    with multiprocessing.get_context("fork").Pool(min(32, os.cpu_count() or 1)) as pool: encs = {n: pool.map(_enc, s, chunksize=16) for n, s in sets.items()}   # before CUDA starts
    import torch
    from cleffy.model import CleffyModel, add_lora, load_backbone, load_head, load_lora
    from train_head import batches_by_budget, forward_split
    backbone = load_backbone(a.qwen4, device="cuda"); add_lora(backbone, a.lora_rank, a.lora_rank, a.lora_from); dev = torch.device("cuda")
    for name, d in (w.split("=", 1) for w in a.weights):
        head = load_head(f"{d}/head", device="cuda").float(); load_lora(backbone, f"{d}/lora"); k = 2 if name in a.twice else 1; model = (reading_twice(CleffyModel) if k == 2 else CleffyModel)(backbone, head); head.eval(); backbone.eval(); os.makedirs(f"{a.out}/{name}", exist_ok=True)
        want = next((o.split(":")[1].split(",") for o in a.only if o.split(":")[0] == name), list(sets))
        for s, items in ((k, sets[k]) for k in want):
            path = f"{a.out}/{name}/{s}.jsonl"
            if os.path.exists(path): continue
            t0, n = time.time(), 0
            with torch.no_grad(), open(path + ".tmp", "w") as f:
                for b in batches_by_budget([x for x in zip(items, encs[s]) if x[1] is not None], a.budget, lambda x: k * len(x[1].input_ids)):
                    for (it, e), lg in zip(b, forward_split(model, [e for _, e in b], tok.pad_token_id, dev)):
                        f.write(json.dumps(row(it, {q.question_id: dict(zip(q.option_ids, z.float().softmax(-1).tolist())) for q, z in zip(e.questions, lg)})) + "\n"); n += 1
            os.rename(path + ".tmp", path); print(f"=== scored {name} {s} {n} of {len(items)} records in {time.time() - t0:.0f} s", flush=True)
    print("SCORE-DONE", flush=True)


if __name__ == "__main__":
    main()
