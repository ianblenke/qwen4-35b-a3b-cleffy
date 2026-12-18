#!/usr/bin/env python3
"""Label training records with a Clef teacher: per-question, per-option probabilities.

usage: label.py MODEL_DIR RECORDS_JSONL OUT_JSONL [--ids IDS_TXT] [--budget 65536] [--device cuda]

MODEL_DIR is a Clef release snapshot; its own joint_schema_model.py is used unchanged.
Records are sorted by length and batched up to --budget padded tokens; a batch that runs out of memory is split.
Resumable: ids already in OUT_JSONL are skipped. Each output line: {"id", "teacher", "probs": {qid: {option: p}}}.
"""
import argparse, json, os, sys, time
import multiprocessing

import torch

_TOK = None
_ENC = None


def _encode(line):
    r = json.loads(line)
    return r["id"], _ENC(_TOK, r["record"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("records"); ap.add_argument("out")
    ap.add_argument("--ids", help="only label these ids (one per line)")
    ap.add_argument("--budget", type=int, default=65536, help="padded tokens per batch")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sys.path.insert(0, a.model)
    from joint_schema_model import collate_records, encode_record, load_release_model

    teacher = os.path.basename(os.path.normpath(a.model))
    want = set(open(a.ids).read().split()) if a.ids else None
    done, keep = set(), []
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"]); keep.append(line)
                except json.JSONDecodeError:
                    pass   # a line cut short by a stop; it is relabelled
        with open(a.out, "w") as f:   # rewrite without the cut line, so appends start on a clean line
            f.writelines(keep)
        del keep
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)   # same tokenizer the release processor loads
    t0 = time.time()
    with open(a.records) as f:
        lines = [l for l in f if (want is None or json.loads(l)["id"] in want)]
    lines = [l for l in lines if json.loads(l)["id"] not in done]
    global _TOK, _ENC
    _TOK, _ENC = tok, encode_record   # inherited by the forked workers
    with multiprocessing.get_context("fork").Pool(min(32, os.cpu_count() or 1)) as pool:
        todo = pool.map(_encode, lines, chunksize=64)
    del lines
    # load the model only after the workers are gone (no fork after CUDA initialisation)
    kw = {"offload_ngram_to_cpu": True} if os.environ.get("CLEF_OFFLOAD_NGRAM") else {}   # Clef-2: n-gram table on the CPU
    model, processor = load_release_model(a.model, device=a.device, **kw)
    assert processor.tokenizer.pad_token_id == tok.pad_token_id
    todo.sort(key=lambda x: len(x[1].input_ids))
    total = sum(len(e.input_ids) for _, e in todo)
    print(f"{teacher}: {len(todo)} to label ({len(done)} already done), {total} tokens, encoded in {time.time() - t0:.0f} s",
          flush=True)

    batches, cur = [], []
    for item in todo:
        n = len(item[1].input_ids)
        if cur and n * (len(cur) + 1) > a.budget:
            batches.append(cur); cur = []
        cur.append(item)
    if cur:
        batches.append(cur)

    device = torch.device(a.device)

    def run(batch, f):
        try:
            with torch.inference_mode():
                logits = model(collate_records([e for _, e in batch], tok.pad_token_id, device))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            half = len(batch) // 2
            return run(batch[:half], f) + run(batch[half:], f)
        for (rid, e), lg in zip(batch, logits):
            probs = {q.question_id: {o: round(p, 5) for o, p in zip(q.option_ids, ql.float().softmax(-1).tolist())}
                     for q, ql in zip(e.questions, lg)}
            f.write(json.dumps({"id": rid, "teacher": teacher, "probs": probs}) + "\n")
        return len(batch)

    t1, n_done, tok_done, last = time.time(), 0, 0, 0.0
    with open(a.out, "a") as f:
        for b in batches:
            n_done += run(b, f)
            tok_done += sum(len(e.input_ids) for _, e in b)
            f.flush()
            if time.time() - last > 60:
                last = time.time()
                el = last - t1
                print(f"{teacher} {n_done}/{len(todo)} {el:.0f} s {tok_done / el:.0f} tok/s "
                      f"eta {(total - tok_done) / max(tok_done / el, 1) / 60:.0f} min", flush=True)
    print(f"{teacher} LABEL-DONE {n_done} in {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
