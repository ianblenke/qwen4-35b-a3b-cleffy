#!/usr/bin/env python3
"""Phase 2: train a new joint schema head on a frozen Qwen4-35B-A3B.

usage: train_head.py QWEN4_DIR RECORDS_JSONL LABELS_DIR EVAL_DIR OUT_DIR [options]

RECORDS_JSONL is build_train.py output ({"id","source","variant","weight","record","gold"}); LABELS_DIR holds
clef-flash.jsonl and clef.jsonl from label.py. The teacher target for a record is Clef's distribution where Clef
labelled it, otherwise Clef-flash's. A fixed held-out slice of the training records (whole canonical/aliased groups)
is never trained on; it is scored with the evaluation set and later used to fit temperatures.

Loss per question, averaged over a record's questions and weighted by the record's weight:
  label-smoothed cross-entropy to gold + kl * KL(teacher || student) + brier * Brier to gold
  + rps * ranked probability score to gold (score questions only).

Resumable: OUT_DIR/ckpt holds the head, optimizer and position; a relaunch continues from it.
Progress goes to stdout; OUT_DIR/summary.json gets the held-out and evaluation-set metrics, OUT_DIR/head the head.
"""
import argparse, json, math, os, random, sys, time, zlib
import multiprocessing

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]   # the cleffy package and teacher_eval (python -I drops the script dir)

import torch

from cleffy.model import CleffyModel, collate_records, encode_record, load_backbone, load_head, save_head
from teacher_eval import metrics

_TOK = None


def _encode(line):
    r = json.loads(line)
    return r["id"], encode_record(_TOK, r["record"])


def _encode_eval(item):
    return encode_record(_TOK, item["record"])


def group(rid):
    return rid[:-2] if rid.endswith("-a") else rid


def heldout(rid, frac):
    return zlib.crc32(group(rid).encode()) % 10000 < frac * 10000


def load_labels(d):
    teacher = {}
    for name in ("clef-flash", "clef"):   # clef last: it overrides clef-flash where both exist
        path = os.path.join(d, f"{name}.jsonl")
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    teacher[r["id"]] = r["probs"]
    return teacher


def make_targets(enc, gold, teacher):
    """Per question: (gold vector, teacher vector or None, is_score) in the encoder's option order."""
    out = []
    for q in enc.questions:
        g = torch.tensor([float(gold[q.question_id].get(o, 0.0)) for o in q.option_ids])
        t = None
        if teacher is not None and q.question_id in teacher:
            t = torch.tensor([float(teacher[q.question_id].get(o, 0.0)) for o in q.option_ids]).clamp_min(1e-6)
            t = t / t.sum()
        out.append((g / g.sum(), t, q.question_type == 2))
    return out


def question_loss(z, g, t, is_score, a):
    z = z.float()
    logp = torch.log_softmax(z, -1)
    p = logp.exp()
    k = z.shape[-1]
    smooth = (1 - a.smoothing) * g + a.smoothing / k
    parts = {"ce": -(smooth * logp).sum(), "brier": ((p - g) ** 2).sum()}
    if t is not None:
        parts["kl"] = (t * (t.log() - logp)).sum()
    if is_score and k > 1:
        parts["rps"] = ((p.cumsum(-1) - g.cumsum(-1)) ** 2).sum() / (k - 1)
    total = parts["ce"] + a.brier * parts["brier"] + a.kl * parts.get("kl", 0.0) + a.rps * parts.get("rps", 0.0)
    return total, parts


def batches_by_budget(items, budget, length):
    out, cur = [], []
    for it in sorted(items, key=length):
        if cur and length(it) * (len(cur) + 1) > budget:
            out.append(cur); cur = []
        cur.append(it)
    if cur:
        out.append(cur)
    return out


def forward_split(model, encs, pad, device):
    """Per-record logits for a list of encoded records; a batch that runs out of GPU memory is split in half.
    The retry runs after the except block: inside it the failed attempt's tensors are still held by the traceback."""
    try:
        return model(collate_records(encs, pad, device))
    except torch.OutOfMemoryError:
        if len(encs) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(encs) // 2
    return forward_split(model, encs[:half], pad, device) + forward_split(model, encs[half:], pad, device)


def train_batch(model, b, total_w, a, pad, device, acc):
    """Forward, loss and backward for batch b, with gradients scaled by 1/total_w (the whole batch's weight).
    Only the forward and loss are retried after an out-of-memory error, so no gradient is ever half-applied;
    the halves run one after the other and their gradients add up to the full batch's."""
    try:
        logits = model(collate_records([d[1] for d in b], pad, device))
        loss_sum = 0.0
        for (rid, enc, targets, w, source), lg in zip(b, logits):
            rec = 0.0
            for z, (g, t, sc) in zip(lg, targets):
                ql, parts = question_loss(z, g.to(device), t.to(device) if t is not None else None, sc, a)
                rec = rec + ql
                for k_, v in parts.items():   # summed on the device; read once per log line
                    acc[k_] = acc[k_] + v.detach() * (w / len(targets))
            loss_sum = loss_sum + w * rec / len(targets)
    except torch.OutOfMemoryError:
        if len(b) == 1:
            raise
        loss_sum = None
    if loss_sum is None:   # out of memory: retry as two halves, outside the except block
        logits = None
        torch.cuda.empty_cache()
        half = len(b) // 2
        train_batch(model, b[:half], total_w, a, pad, device, acc)
        train_batch(model, b[half:], total_w, a, pad, device, acc)
        return
    (loss_sum / total_w).backward()
    acc["loss"] = acc["loss"] + loss_sum.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qwen4"); ap.add_argument("records"); ap.add_argument("labels"); ap.add_argument("eval")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int, default=32768, help="padded tokens per batch")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-hours", type=float, default=0, help="stop (and save) after this long; 0 = no limit")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--brier", type=float, default=0.5)
    ap.add_argument("--rps", type=float, default=0.5)
    ap.add_argument("--heldout", type=float, default=0.02, help="fraction of record groups held out")
    ap.add_argument("--heldout-max", type=int, default=2000, help="held-out records scored at each evaluation")
    ap.add_argument("--eval-tasks", default="ag_news,banking77,clinc150,emotion")
    ap.add_argument("--eval-limit", type=int, default=0, help="items per task for the evaluation set, 0 = all")
    ap.add_argument("--eval-every", type=float, default=0, help="minutes between held-out evaluations, 0 = end only")
    ap.add_argument("--ckpt-every", type=float, default=30, help="minutes between checkpoints")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training records (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); torch.manual_seed(a.seed)

    from transformers import AutoTokenizer
    global _TOK
    tok = AutoTokenizer.from_pretrained(os.path.join(a.qwen4, "tokenizer-compat"))   # plain tokenizer.json
    _TOK = tok
    t0 = time.time()
    with open(a.records) as f:
        lines = f.readlines()
    if a.limit:
        lines = lines[: a.limit]
    meta = {}
    for line in lines:
        r = json.loads(line)
        meta[r["id"]] = (r["source"], float(r.get("weight", 1.0)), r["gold"])
    teacher = load_labels(a.labels)
    evals = {}
    for task in a.eval_tasks.split(","):
        items = [json.loads(l) for l in open(os.path.join(a.eval, f"{task}.jsonl"))]
        if a.eval_limit:
            keep = set(sorted({it["id"] for it in items})[: a.eval_limit])
            items = [it for it in items if it["id"] in keep]
        evals[task] = items
    with multiprocessing.get_context("fork").Pool(min(32, os.cpu_count() or 1)) as pool:   # before CUDA starts
        encoded = pool.map(_encode, lines, chunksize=64)
        eval_enc = {task: pool.map(_encode_eval, items, chunksize=16) for task, items in evals.items()}
    del lines
    data = []
    for rid, enc in encoded:
        source, weight, gold = meta[rid]
        data.append((rid, enc, make_targets(enc, gold, teacher.get(rid)), weight, source))
    del encoded, teacher
    train = [d for d in data if not heldout(d[0], a.heldout)]
    held = [d for d in data if heldout(d[0], a.heldout)]
    random.Random(a.seed).shuffle(held)
    held = held[: a.heldout_max]
    n_tok = sum(len(d[1].input_ids) for d in train)
    print(f"{len(train)} train records ({n_tok} tokens), {len(held)} held out, "
          f"{sum(len(v) for v in evals.values())} eval items; prepared in {time.time() - t0:.0f} s", flush=True)

    device = torch.device(a.device)
    pad = tok.pad_token_id
    t0 = time.time()
    backbone = load_backbone(a.qwen4, device=a.device)
    print(f"backbone loaded in {time.time() - t0:.0f} s", flush=True)
    ckpt = os.path.join(a.out, "ckpt")
    head = load_head(None, device=a.device).float()
    model = CleffyModel(backbone, head)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    batches = batches_by_budget(train, a.budget, lambda d: len(d[1].input_ids))
    total_steps = int(len(batches) * a.epochs)
    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        frac = min(1.0, (step - a.warmup) / max(1, total_steps - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))

    step = 0
    if os.path.exists(os.path.join(ckpt, "state.pt")):
        head.load_state_dict(load_head(ckpt, device=a.device).float().state_dict())
        st = torch.load(os.path.join(ckpt, "state.pt"), map_location=device, weights_only=False)
        opt.load_state_dict(st["opt"]); step = st["step"]
        print(f"resumed at step {step}", flush=True)

    def save_ckpt():
        save_head(head, ckpt + ".tmp")
        torch.save({"opt": opt.state_dict(), "step": step}, os.path.join(ckpt + ".tmp", "state.pt"))
        if os.path.exists(ckpt):
            os.rename(ckpt, ckpt + ".old")
        os.rename(ckpt + ".tmp", ckpt)
        if os.path.exists(ckpt + ".old"):
            import shutil; shutil.rmtree(ckpt + ".old")

    def evaluate(full):
        head.eval()
        res = {"step": step}
        with torch.no_grad():
            rows, losses = [], []
            for b in batches_by_budget(held, a.budget, lambda d: len(d[1].input_ids)):
                logits = forward_split(model, [d[1] for d in b], pad, device)
                for (rid, enc, targets, w, source), lg in zip(b, logits):
                    for q, z, (g, t, sc) in zip(enc.questions, lg, targets):
                        g, t = g.to(device), (t.to(device) if t is not None else None)
                        losses.append(question_loss(z, g, t, sc, a)[0].item())
                        p = torch.softmax(z.float(), -1)
                        if g.max() >= 0.99:   # hard gold: accuracy and calibration
                            opts = list(q.option_ids)
                            lab = opts[int(g.argmax())]
                            pred = opts[int(p.argmax())]
                            rows.append({"source": source.split("/")[0], "label": lab, "pred": pred, "label_desc": lab,
                                         "pred_desc": pred, "probs": dict(zip(opts, p.tolist())),
                                         "teacher_agree": None if t is None else int(t.argmax()) == int(p.argmax())})
            res["heldout"] = {"loss": round(sum(losses) / max(1, len(losses)), 4)}
            for src in sorted({r["source"] for r in rows}):
                sub = [r for r in rows if r["source"] == src]
                m = metrics(sub)
                agree = [r["teacher_agree"] for r in sub if r["teacher_agree"] is not None]
                m["teacher_agreement"] = round(sum(agree) / len(agree), 4) if agree else None
                del m["macro_f1"]
                res["heldout"][src] = m
            if full:
                for task, items in evals.items():
                    erows = []
                    pairs = list(zip(items, eval_enc[task]))
                    for b in batches_by_budget(pairs, a.budget, lambda x: len(x[1].input_ids)):
                        logits = forward_split(model, [e for _, e in b], pad, device)
                        for (it, e), lg in zip(b, logits):
                            probs = dict(zip(e.questions[0].option_ids, lg[0].float().softmax(-1).tolist()))
                            pred = max(probs, key=probs.get)
                            crit = it["record"]["questions"]["label"]["criteria"]
                            erows.append({"variant": it["variant"], "label": it["label"], "pred": pred,
                                          "label_desc": crit[it["label"]], "pred_desc": crit[pred], "probs": probs})
                    res[task] = {v: metrics([r for r in erows if r["variant"] == v]) for v in ("canonical", "aliased")}
                    print(f"eval {task}: " + json.dumps(res[task]), flush=True)
        head.train()
        print("EVAL " + json.dumps(res), flush=True)
        with open(os.path.join(a.out, "evals.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")
        return res

    head.train()
    step0 = step
    t_start = last_log = last_ckpt = last_eval = time.time()
    acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "brier": 0.0, "rps": 0.0, "n": 0, "tok": 0}
    stopped = "done"
    while step < total_steps:
        epoch, pos = divmod(step, len(batches))
        order = list(range(len(batches)))
        random.Random(a.seed + epoch).shuffle(order)
        b = batches[order[pos]]
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step)
        total_w = sum(d[3] for d in b)
        opt.zero_grad(set_to_none=True)
        train_batch(model, b, total_w, a, pad, device, acc)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        step += 1
        acc["n"] += total_w
        acc["tok"] += sum(len(d[1].input_ids) for d in b)
        now = time.time()
        if now - last_log > 60:
            n = max(acc["n"], 1e-9)
            print(f"step {step}/{total_steps} " + " ".join(f"{k} {float(acc[k]) / n:.4f}" for k in ("loss", "ce", "kl", "brier", "rps"))
                  + f" lr {lr_at(step):.2e} {acc['tok'] / (now - last_log):.0f} tok/s "
                  + f"eta {(total_steps - step) * (now - t_start) / max(1, step - step0) / 60:.0f} min", flush=True)
            acc = dict.fromkeys(acc, 0.0); last_log = now
        if now - last_ckpt > a.ckpt_every * 60:
            save_ckpt(); last_ckpt = now
        if a.eval_every and now - last_eval > a.eval_every * 60:
            evaluate(full=False); last_eval = time.time()
        if a.max_hours and now - t_start > a.max_hours * 3600:
            stopped = "time limit"
            break
    save_ckpt()
    save_head(head, os.path.join(a.out, "head"))
    res = evaluate(full=True)
    res["stopped"] = stopped
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"TRAIN-DONE {stopped} at step {step}", flush=True)


if __name__ == "__main__":
    main()
