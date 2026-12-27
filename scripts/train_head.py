#!/usr/bin/env python3
"""Phases 2 and 3: train the joint schema head on Qwen4-35B-A3B, frozen (phase 2) or with a LoRA adapter (phase 3).

usage: train_head.py QWEN4_DIR RECORDS_JSONL LABELS_DIR EVAL_DIR OUT_DIR [options]

RECORDS_JSONL is build_train.py output ({"id","source","variant","weight","record","gold"}); LABELS_DIR holds
clef-flash.jsonl and clef.jsonl from label.py. The teacher target for a record is Clef's distribution where Clef
labelled it, otherwise Clef-flash's. A fixed held-out slice of the training records (whole canonical/aliased groups)
is never trained on; it is scored with the evaluation set and later used to fit temperatures.

Loss per question, averaged over a record's questions and weighted by the record's weight:
  label-smoothed cross-entropy to gold + kl * KL(teacher || student) + brier * Brier to gold
  + rps * ranked probability score to gold (score questions only).

With --lora-rank R > 0 a LoRA adapter on the attention, linear-attention and shared-expert projections of layers
--lora-from..39 trains with the head (start from a phase-2 head with --head-init). --cons adds a consistency loss between
each canonical record and its aliased copy (symmetric KL over the option mapping recovered from the descriptions).

Resumable: OUT_DIR/ckpt holds the head, adapter, optimizer and position; a relaunch continues from it.
Progress goes to stdout; OUT_DIR/summary.json gets the held-out and evaluation-set metrics, OUT_DIR/head the head.
"""
import argparse, collections, json, math, os, random, sys, time, zlib
import multiprocessing

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]   # the cleffy package and teacher_eval (python -I drops the script dir)

import torch

from cleffy.model import (CleffyModel, add_lora, collate_records, encode_record, load_backbone, load_head,
                          load_lora, save_head, save_lora, set_image_processor)
from teacher_eval import metrics
from unseen_metrics import unseen_metrics

_TOK = None


def _encode(line):
    r = json.loads(line)
    return r["id"], encode_record(_TOK, r["record"])


def _encode_eval(item):
    return encode_record(_TOK, item["record"])


# mate: for an aliased item, (id of its canonical copy, {question id: index that reorders its options into the canonical order,
# or None when the option ids are identical}); None for everything else. reps: 2 when the backbone reads the record twice in a row
Item = collections.namedtuple("Item", "rid enc targets weight source mate reps", defaults=(1,))


def _readable(name):   # the option-name rendering build_train.alias() uses
    return name.replace("_", " ")


def option_index(cq, aq, c_opts, a_opts):
    """How to reorder an aliased question's options into the canonical order, or False if the two cannot be matched.
    Returns None when the option ids are the same set (nothing to reorder)."""
    if set(c_opts) == set(a_opts):
        return None if list(c_opts) == list(a_opts) else [a_opts.index(o) for o in c_opts]
    # an aliased option's description is the readable name, "readable name: description", or (when the readable name is
    # overridden, as for CLINC150's out-of-scope option) the original description; accept a unique match among those
    cands = collections.defaultdict(list)
    for name, d in cq["criteria"].items():
        for c in {_readable(name), d, f"{_readable(name)}: {d}"} - {None}:
            cands[c].append(name)
    back = {}
    for key, d in aq["criteria"].items():
        hit = cands.get(d, [])
        if len(hit) != 1 or hit[0] in back:
            return False
        back[hit[0]] = key
    if set(back) != set(c_opts) or len(back) != len(a_opts):
        return False
    return [a_opts.index(back[o]) for o in c_opts]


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


def item_size(it):
    return it.reps * len(it.enc.input_ids)


def readings(rid, length, share, limit):
    """2 for about `share` of the record groups, if the doubled record stays within `limit` tokens; otherwise 1."""
    return 2 if zlib.crc32(f"twice:{group(rid)}".encode()) % 10000 < share * 10000 and 2 * length <= limit else 1


def unit_batches(units, budget):
    """Batch units (a canonical record with its aliased copy, or one record) by padded size, keeping each unit whole."""
    size = lambda u: max(item_size(it) for it in u)
    out, cur, n = [], [], 0
    for u in sorted(units, key=size):
        if cur and size(u) * (n + len(u)) > budget:
            out.append(cur); cur, n = [], 0
        cur.append(u); n += len(u)
    if cur:
        out.append(cur)
    return out


def consistency(items, logits):
    """Symmetric KL between each aliased item's predictions and its canonical copy's, over matched options.
    Returns (sum over aliased items of weight * mean over questions, count of such items)."""
    by_id = {it.rid: (it, lg) for it, lg in zip(items, logits)}
    total, n = 0.0, 0
    for it, lg in zip(items, logits):
        if it.mate is None or it.mate[0] not in by_id:
            continue
        c_it, c_lg = by_id[it.mate[0]]
        c_pos = {q.question_id: i for i, q in enumerate(c_it.enc.questions)}
        a_pos = {q.question_id: i for i, q in enumerate(it.enc.questions)}
        terms = []
        for qid, idx in it.mate[1].items():
            za, zc = lg[a_pos[qid]].float(), c_lg[c_pos[qid]].float()
            if idx is not None:
                za = za[torch.as_tensor(idx, device=za.device)]
            la, lc = torch.log_softmax(za, -1), torch.log_softmax(zc, -1)
            terms.append(0.5 * ((lc.exp() * (lc - la)).sum() + (la.exp() * (la - lc)).sum()))
        if terms:
            total = total + it.weight * sum(terms) / len(terms); n += 1
    return total, n


def forward_split(model, encs, pad, device, reps=None):
    """Per-record logits for a list of encoded records; a batch that runs out of GPU memory is split in half.
    The retry runs after the except block: inside it the failed attempt's tensors are still held by the traceback."""
    try:
        return model({**collate_records(encs, pad, device), "repeat": reps})
    except torch.OutOfMemoryError:
        if len(encs) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(encs) // 2
    return (forward_split(model, encs[:half], pad, device, reps and reps[:half])
            + forward_split(model, encs[half:], pad, device, reps and reps[half:]))


def train_batch(model, units, total_w, a, pad, device, acc, once=False):
    """Forward, loss and backward for a batch of units, with gradients scaled by 1/total_w (the whole batch's weight).
    Only the forward and loss are retried after an out-of-memory error, so no gradient is ever half-applied;
    the halves (split between units, so a pair stays together) run one after the other and their gradients add up.
    A single pair is kept whole even when it is over the budget. If both copies are long and read twice, it is read once instead; if that still does
    not fit, the copies run on their own, without the consistency term. Only a single record read once that does not fit raises."""
    items = [it for u in units for it in u]
    reps = [1 if once else getattr(it, "reps", 1) for it in items]
    if len(units) == 1 and len(items) > 1 and len(items) * max(r * len(it.enc.input_ids) for r, it in zip(reps, items)) > 1.2 * getattr(a, "budget", math.inf):
        reps = [1] * len(items)
    try:
        logits = model({**collate_records([it.enc for it in items], pad, device), "repeat": reps})
        loss_sum = 0.0
        for it, lg in zip(items, logits):
            rec = 0.0
            for z, (g, t, sc) in zip(lg, it.targets):
                ql, parts = question_loss(z, g.to(device), t.to(device) if t is not None else None, sc, a)
                rec = rec + ql
                for k_, v in parts.items():   # summed on the device; read once per log line
                    acc[k_] = acc[k_] + v.detach() * (it.weight / len(it.targets))
            loss_sum = loss_sum + it.weight * rec / len(it.targets)
        if a.cons:
            cons, n_cons = consistency(items, logits)
            if n_cons:
                acc["cons"] = acc["cons"] + cons.detach()
                loss_sum = loss_sum + a.cons * cons
    except torch.OutOfMemoryError:
        if len(items) == 1 and max(reps) == 1:
            raise
        loss_sum = None
    if loss_sum is None:   # out of memory: retry in smaller pieces, outside the except block
        logits = None
        torch.cuda.empty_cache()
        if len(units) == 1:
            print(f"out of memory on {len(items)} x {max(len(it.enc.input_ids) for it in items)} tokens read {max(reps)}x: {'read once' if max(reps) > 1 else 'one at a time'}", flush=True)
            for part in ([units[0]] if max(reps) > 1 else [[it] for it in items]):
                train_batch(model, [part], total_w, a, pad, device, acc, once=True)
            return
        half = len(units) // 2
        train_batch(model, units[:half], total_w, a, pad, device, acc)
        train_batch(model, units[half:], total_w, a, pad, device, acc)
        return
    (loss_sum / total_w).backward()
    acc["loss"] = acc["loss"] + loss_sum.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qwen4"); ap.add_argument("records"); ap.add_argument("labels"); ap.add_argument("eval")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int, default=32768, help="padded tokens per batch")
    ap.add_argument("--accum", type=int, default=1, help="batches per optimizer step; every record in the step counts equally")
    ap.add_argument("--twice", type=float, default=0.0, help="share of the records the backbone reads twice in a row; the head sees the second reading")
    ap.add_argument("--twice-max", type=int, default=12288, help="a record that would be longer than this when doubled is read once")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-hours", type=float, default=0, help="stop (and save) after this long; 0 = no limit")
    ap.add_argument("--lr", type=float, default=3e-4, help="head learning rate")
    ap.add_argument("--lora-rank", type=int, default=0, help="0 = frozen backbone (phase 2)")
    ap.add_argument("--lora-alpha", type=float, default=0, help="default = rank")
    ap.add_argument("--lora-from", type=int, default=25, help="first adapted layer; the last layer is the last of the model")
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--head-init", help="start the head from a saved head directory (the phase-2 head)")
    ap.add_argument("--lora-init", help="start the adapter from a saved adapter directory (needs the same rank and --lora-from)")
    ap.add_argument("--order-seed", type=int, help="seed of the batch order only (default --seed; --seed also picks the held-out slice)")
    ap.add_argument("--save-probs", action="store_true", help="write every scored item's probabilities to OUT_DIR/probs.jsonl at the final evaluation")
    ap.add_argument("--backbone-dtype", default="bfloat16", choices=["bfloat16", "float32"],
                    help="float32 only for CPU smoke tests: bf16 backward is extremely slow on the CPU")
    ap.add_argument("--unseen", help="build_unseen.py output, scored in the final evaluation")
    ap.add_argument("--cons", type=float, default=0.0, help="weight of the canonical/aliased consistency loss")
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
    from transformers import AutoImageProcessor
    set_image_processor(AutoImageProcessor.from_pretrained(a.qwen4))   # only used by records with images (CLEFFY_IMAGE_ROOT)
    t0 = time.time()
    with open(a.records) as f:
        lines = f.readlines()
    if a.limit:
        lines = lines[: a.limit]
    meta, qs_by_id = {}, {}
    for line in lines:
        r = json.loads(line)
        meta[r["id"]] = (r["source"], float(r.get("weight", 1.0)), r["gold"])
        qs_by_id[r["id"]] = r["record"]["questions"]
    teacher = load_labels(a.labels)
    evals = {}
    for task in a.eval_tasks.split(","):
        items = [json.loads(l) for l in open(os.path.join(a.eval, f"{task}.jsonl"))]
        if a.eval_limit:
            keep = set(sorted({it["id"] for it in items})[: a.eval_limit])
            items = [it for it in items if it["id"] in keep]
        evals[task] = items
    unseen = [json.loads(l) for l in open(a.unseen)] if a.unseen else []
    with multiprocessing.get_context("fork").Pool(min(32, os.cpu_count() or 1)) as pool:   # before CUDA starts
        encoded = pool.map(_encode, lines, chunksize=64)
        eval_enc = {task: pool.map(_encode_eval, items, chunksize=16) for task, items in evals.items()}
        unseen_enc = pool.map(_encode_eval, unseen, chunksize=16)
    del lines
    enc_by_id = dict(encoded)
    mates, unmatched = {}, 0
    for rid, enc in enc_by_id.items():
        if not rid.endswith("-a") or group(rid) not in enc_by_id:
            continue
        c_enc, c_qs, a_qs = enc_by_id[group(rid)], qs_by_id[group(rid)], qs_by_id[rid]
        c_pos = {q.question_id: q for q in c_enc.questions}
        idxs = {}
        for q in enc.questions:
            cq = c_pos.get(q.question_id)
            idx = option_index(c_qs[q.question_id], a_qs[q.question_id], list(cq.option_ids), list(q.option_ids)) if cq else False
            if idx is not False:
                idxs[q.question_id] = idx
            else:
                unmatched += 1
        if idxs:
            mates[rid] = (group(rid), idxs)
    del qs_by_id
    data = []
    for rid, enc in encoded:
        source, weight, gold = meta[rid]
        data.append(Item(rid, enc, make_targets(enc, gold, teacher.get(rid)), weight, source, mates.get(rid),
                         readings(rid, len(enc.input_ids), a.twice, a.twice_max)))
    del encoded, enc_by_id, teacher
    train = [d for d in data if not heldout(d.rid, a.heldout)]
    held = [d for d in data if heldout(d.rid, a.heldout)]
    random.Random(a.seed).shuffle(held)
    held = held[: a.heldout_max]
    n_tok = sum(item_size(d) for d in train)
    by_rid = {d.rid: d for d in train}
    units, used = [], set()
    if a.cons:   # a canonical record and its aliased copy travel together, so their predictions can be compared
        for d in train:
            if d.mate is not None and d.mate[0] in by_rid:
                units.append([by_rid[d.mate[0]], d]); used.update((d.rid, d.mate[0]))
    units += [[d] for d in train if d.rid not in used]
    print(f"{len(train)} train records ({n_tok} tokens, {sum(d.reps == 2 for d in train)} read twice, {sum(len(u) == 2 for u in units)} canonical/aliased pairs, "
          f"{unmatched} unmatched aliased questions), {len(held)} held out, "
          f"{sum(len(v) for v in evals.values())} eval items; prepared in {time.time() - t0:.0f} s", flush=True)

    device = torch.device(a.device)
    pad = tok.pad_token_id
    t0 = time.time()
    backbone = load_backbone(a.qwen4, device=a.device, dtype=getattr(torch, a.backbone_dtype))
    print(f"backbone loaded in {time.time() - t0:.0f} s", flush=True)
    ckpt = os.path.join(a.out, "ckpt")
    head = load_head(a.head_init, device=a.device).float()
    groups = [{"params": list(head.parameters()), "lr": a.lr, "base": a.lr, "weight_decay": a.weight_decay}]
    if a.lora_rank:
        lora = add_lora(backbone, a.lora_rank, a.lora_alpha or a.lora_rank, a.lora_from)
        groups.append({"params": lora, "lr": a.lora_lr, "base": a.lora_lr, "weight_decay": 0.0})
        if a.lora_init:
            load_lora(backbone, a.lora_init)
        print(f"LoRA rank {a.lora_rank} on layers {a.lora_from}-{backbone.config.text_config.num_hidden_layers - 1}: {sum(p.numel() for p in lora) / 1e6:.1f} M parameters",
              flush=True)
    model = CleffyModel(backbone, head, train_backbone=bool(a.lora_rank))
    opt = torch.optim.AdamW(groups)

    batches = unit_batches(units, a.budget)
    per_epoch = len(batches) // a.accum   # a remainder of fewer than --accum batches is dropped; the shuffle picks which
    total_steps = int(per_epoch * a.epochs)
    def lr_factor(step):
        if step < a.warmup:
            return (step + 1) / a.warmup
        frac = min(1.0, (step - a.warmup) / max(1, total_steps - a.warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac))

    step = 0
    if os.path.exists(os.path.join(ckpt, "state.pt")):
        head.load_state_dict(load_head(ckpt, device=a.device).float().state_dict())
        if a.lora_rank:
            load_lora(backbone, ckpt)
        st = torch.load(os.path.join(ckpt, "state.pt"), map_location=device, weights_only=False)
        opt.load_state_dict(st["opt"]); step = st["step"]
        print(f"resumed at step {step}", flush=True)

    def save_ckpt():
        save_head(head, ckpt + ".tmp")
        if a.lora_rank:
            save_lora(backbone, ckpt + ".tmp", a.lora_rank, a.lora_alpha or a.lora_rank, a.lora_from)
        torch.save({"opt": opt.state_dict(), "step": step}, os.path.join(ckpt + ".tmp", "state.pt"))
        if os.path.exists(ckpt):
            os.rename(ckpt, ckpt + ".old")
        os.rename(ckpt + ".tmp", ckpt)
        if os.path.exists(ckpt + ".old"):
            import shutil; shutil.rmtree(ckpt + ".old")

    def evaluate(full):
        head.eval(); backbone.eval()
        res = {"step": step}
        dump = []   # per-item probabilities for --save-probs (final evaluation only)
        with torch.no_grad():
            rows, losses = [], []
            for b in batches_by_budget(held, a.budget, item_size):
                logits = forward_split(model, [d.enc for d in b], pad, device, [d.reps for d in b])
                for it, lg in zip(b, logits):
                    source = it.source
                    for q, z, (g, t, sc) in zip(it.enc.questions, lg, it.targets):
                        g, t = g.to(device), (t.to(device) if t is not None else None)
                        losses.append(question_loss(z, g, t, sc, a)[0].item())
                        p = torch.softmax(z.float(), -1)
                        if g.max() >= 0.99:   # hard gold: accuracy and calibration
                            opts = list(q.option_ids)
                            lab = opts[int(g.argmax())]
                            pred = opts[int(p.argmax())]
                            rows.append({"source": "/".join(source.split("/")[:2]) if source.startswith("v2/") else source.split("/")[0], "label": lab, "pred": pred, "label_desc": lab,
                                         "pred_desc": pred, "probs": dict(zip(opts, p.tolist())),
                                         "teacher_agree": None if t is None else int(t.argmax()) == int(p.argmax())})
            dump += [{"set": "heldout", "source": r["source"], "label": r["label"], "probs": r["probs"]} for r in rows]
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
                    dump += [{"set": "eval", "task": task, "variant": r["variant"], "label": r["label"], "probs": r["probs"]} for r in erows]
                    res[task] = {v: metrics([r for r in erows if r["variant"] == v]) for v in ("canonical", "aliased")
                                 if any(r["variant"] == v for r in erows)}
                    print(f"eval {task}: " + json.dumps(res[task]), flush=True)
                if unseen:
                    urows = []
                    for b in batches_by_budget(list(zip(unseen, unseen_enc)), a.budget, lambda x: len(x[1].input_ids)):
                        logits = forward_split(model, [e for _, e in b], pad, device)
                        for (r, e), lg in zip(b, logits):
                            for q, z in zip(e.questions, lg):
                                urows.append({"source": r["source"], "gold": r["gold"][q.question_id],
                                              "probs": dict(zip(q.option_ids, z.float().softmax(-1).tolist()))})
                    dump += [{"set": "unseen", "source": r["source"], "gold": r["gold"], "probs": r["probs"]} for r in urows]
                    res["unseen"] = unseen_metrics(urows)
                    print("unseen: " + json.dumps({k: v for k, v in res["unseen"].items() if k.endswith("/ALL") or k.startswith("localllama")}), flush=True)
        head.train()
        if a.lora_rank:
            backbone.train()
        if a.save_probs and full:
            with open(os.path.join(a.out, "probs.jsonl"), "w") as f:
                for d in dump:
                    f.write(json.dumps(d) + "\n")
        print("EVAL " + json.dumps(res), flush=True)
        with open(os.path.join(a.out, "evals.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")
        return res

    head.train()
    if a.lora_rank:
        backbone.train()   # enables gradient checkpointing in the adapted layers
    step0 = step
    t_start = last_log = last_ckpt = last_eval = time.time()
    acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "brier": 0.0, "rps": 0.0, "cons": 0.0, "n": 0, "tok": 0}
    stopped, dropped = "done", 0
    while step < total_steps:
        epoch, pos = divmod(step, per_epoch)
        order = list(range(len(batches)))
        random.Random((a.seed if a.order_seed is None else a.order_seed) + epoch).shuffle(order)
        now_batches = [batches[i] for i in order[pos * a.accum: (pos + 1) * a.accum]]
        for g_ in opt.param_groups:
            g_["lr"] = g_["base"] * lr_factor(step)
        total_w = sum(it.weight for b in now_batches for u in b for it in u)
        opt.zero_grad(set_to_none=True)
        lost = False
        try:
            for b in now_batches:
                train_batch(model, b, total_w, a, pad, device, acc)
        except torch.OutOfMemoryError:     # in the backward pass, or a record that never fits: gradients may be half applied, so this step is dropped
            lost = True
        if lost:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            step += 1; dropped += 1
            print(f"step {step} dropped: out of memory ({dropped} so far)", flush=True)
            if dropped > total_steps // 100 + 3:
                raise RuntimeError("too many steps dropped for lack of memory")
            continue
        torch.nn.utils.clip_grad_norm_([p for g_ in groups for p in g_["params"]], 1.0)
        opt.step()
        step += 1
        acc["n"] += total_w
        acc["tok"] += sum(item_size(it) for b in now_batches for u in b for it in u)
        now = time.time()
        if now - last_log > 60:
            n = max(acc["n"], 1e-9)
            print(f"step {step}/{total_steps} " + " ".join(f"{k} {float(acc[k]) / n:.4f}" for k in ("loss", "ce", "kl", "brier", "rps", "cons"))
                  + f" lr {opt.param_groups[0]['base'] * lr_factor(step):.2e} {acc['tok'] / (now - last_log):.0f} tok/s "
                  + (f"mem {torch.cuda.max_memory_allocated() / 2**30:.0f}G " if torch.cuda.is_available() else "")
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
    if a.lora_rank:
        save_lora(backbone, os.path.join(a.out, "lora"), a.lora_rank, a.lora_alpha or a.lora_rank, a.lora_from)
    res = evaluate(full=True)
    res["stopped"], res["dropped_steps"] = stopped, dropped
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"TRAIN-DONE {stopped} at step {step}", flush=True)


if __name__ == "__main__":
    main()
