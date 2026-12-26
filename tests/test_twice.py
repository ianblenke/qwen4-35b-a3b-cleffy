"""Reading a request twice: a tiny random Qwen4 on the CPU, through the model class, the trainer and the scorer.
Run with a Python that has torch and transformers: python tests/test_twice.py TOKENIZER_DIR   (TOKENIZER_DIR: the model's tokenizer-compat directory)"""
import json, os, random, shutil, subprocess, sys, tempfile
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import cleffy.model as M
M.HEAD_CONFIG.update(hidden_size=64, width=32, routing_layers=1, layers=1, heads=4, feedforward=64)
import train_head as T


def tiny(path):
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    text = dict(vocab_size=248320, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=4,
                linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2, hc_lowrank=8, ngram_vocab_size_base=1000, split_ngram_parts=4,
                heads_per_ngram=2, ngram_size=3, indexer_n_heads=2, indexer_head_dim=16)
    if os.environ.get("TINY_TEXT"): text.update(json.loads(os.environ["TINY_TEXT"]))
    cfg = Qwen4MoeConfig(text_config=text, vision_config=dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64))
    torch.manual_seed(0); m = Qwen4MoeForConditionalGeneration(cfg).float(); m.save_pretrained(path); return m


def old_twice(model, batch):
    """The code behind results/v4-trial.md (score_sets.py at 7a788d5)."""
    ids, mask = batch["input_ids"], batch["attention_mask"]; n = mask.sum(1).tolist(); w = max(n)
    two = torch.full((len(n), 2 * w), int(ids[0, -1]), dtype=ids.dtype); att = torch.zeros_like(two)
    for i, k in enumerate(n): two[i, :k] = ids[i, :k]; two[i, k:2 * k] = ids[i, :k]; att[i, :2 * k] = 1
    h = model.backbone.model.language_model(input_ids=two, attention_mask=att, use_cache=False, return_dict=True).last_hidden_state
    second = h.new_zeros(len(n), w, h.shape[-1])
    for i, k in enumerate(n): second[i, :k] = h[i, k:2 * k]
    t = next(model.head.parameters()).dtype
    return model.head(second.to(t), ids, mask, batch["records"], M._RowCast(model.backbone.get_output_embeddings().weight, t))


def record(i, rng):
    o = rng.sample(["red", "green", "blue", "a long shade of grey", "none"], 3); g = rng.choice(o)
    qs = {"colour": {"type": "choice", "instructions": "Which colour?", "criteria": {k: None for k in o}}, "ok": {"type": "noul", "instructions": "Is it fine?"}}
    return {"id": f"t-{i}", "source": "tiny/x", "variant": "canonical", "weight": 1.0, "record": {"state": f"The {g} thing. " * rng.randint(1, 12), "questions": qs},
            "gold": {"colour": {k: float(k == g) for k in o}, "ok": {"true": 1.0, "false": 0.0}}}


def same(a, b, tol=1e-5): return all(torch.allclose(x, y, atol=tol) for r, s in zip(a, b) for x, y in zip(r, s))


def main(tokenizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer); d = tempfile.mkdtemp(prefix="cleffy-tiny-"); rng = random.Random(0); recs = [record(i, rng) for i in range(48)]
    try:
        q = f"{d}/qwen"; tiny(q); shutil.copytree(tokenizer, f"{q}/tokenizer-compat"); back = M.load_backbone(q, "cpu", torch.float32); torch.manual_seed(1)
        head = M.load_head(None, "cpu"); [torch.nn.init.normal_(p, std=.1) for p in head.parameters() if p.dim() == 0]; head.eval(); model = M.CleffyModel(back, head)
        encs = [M.encode_record(tok, r["record"]) for r in recs[:5]]; assert len({len(e.input_ids) for e in encs}) > 1; pad = tok.pad_token_id
        with torch.no_grad():
            b = M.collate_records(encs, pad, "cpu"); once = model(b); twice = model({**b, "repeat": [2] * 5}); mixed = model({**b, "repeat": [1, 2, 1, 2, 2]})
            assert same(twice, old_twice(model, b), 1e-6), "differs from the code that was tested"
            assert same(model({**b, "repeat": [1] * 5}), once, 1e-6) and not same(twice, once, 1e-3)
            assert all(same([mixed[i]], [(twice if k == 2 else once)[i]], 1e-4) for i, k in enumerate([1, 2, 1, 2, 2])), "a mixed batch changes the answers"
            assert all(same(model({**M.collate_records([e], pad, "cpu"), "repeat": [2]}), [twice[i]], 1e-4) for i, e in enumerate(encs)), "padding changes the answers"
        # gradients reach the adapter through the second reading
        lora = M.add_lora(back, 4, 4, 2); back.train(); m2 = M.CleffyModel(back, head, True); sum(x.square().sum() for r in m2({**b, "repeat": [2, 1, 2, 1, 2]}) for x in r).backward()
        assert sum(float(p.grad.abs().sum()) > 0 for p in lora if p.grad is not None) > 0
        # the share, the length limit, and pairs that travel together
        n = sum(T.readings(f"r{i}", 100, .8, 12288) == 2 for i in range(5000)); assert 3850 < n < 4150 and T.readings("r1", 7000, 1.0, 12288) == 1 and all(T.readings(f"r{i}", 9, .5, 99) == T.readings(f"r{i}-a", 9, .5, 99) for i in range(200))
        # the real trainer and scorer, end to end, with a stop and a resume in the middle
        os.makedirs(f"{d}/lab"); os.makedirs(f"{d}/ev"); w = lambda p, rs: open(p, "w").writelines(json.dumps(r) + "\n" for r in rs); w(f"{d}/mix.jsonl", recs)
        w(f"{d}/ev/banking77.jsonl", [{"id": f"b{i}", "variant": "canonical", "label": "x", "record": {"state": "hello", "questions": {"label": {"type": "choice", "instructions": "?", "criteria": {"x": "one", "y": "two"}}}}} for i in range(3)])
        w(f"{d}/set.jsonl", recs[:9]); w(f"{d}/lab/clef-flash.jsonl", [{"id": recs[0]["id"], "probs": recs[0]["gold"]}])
        shim = f"{d}/shim.py"; open(shim, "w").write(f"import sys, runpy; sys.path[:0] = [{ROOT!r}, {ROOT + '/scripts'!r}]\nimport transformers, cleffy.model as M\nM.HEAD_CONFIG.update({M.HEAD_CONFIG!r})\n"
             "transformers.AutoImageProcessor.from_pretrained = classmethod(lambda c, *a, **k: None)\n"
             "sys.argv = sys.argv[1:]; runpy.run_path(" + repr(ROOT + "/scripts/") + " + sys.argv[0], run_name='__main__')\n")
        head.requires_grad_(False); M.save_head(head, f"{d}/w/head"); M.save_lora(back, f"{d}/w/lora", 4, 4, 2)
        def run(*a):
            r = subprocess.run([sys.executable, shim, *map(str, a)], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}); assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]; return r.stdout
        common = [q, f"{d}/mix.jsonl", f"{d}/lab", f"{d}/ev", f"{d}/run", "--device", "cpu", "--backbone-dtype", "float32", "--head-init", f"{d}/w/head", "--lora-init", f"{d}/w/lora", "--lora-rank", 4, "--lora-from", 2,
                  "--budget", 1024, "--accum", 2, "--twice", .8, "--eval-tasks", "banking77", "--warmup", 2, "--cons", .5, "--heldout", .1]
        out = run("train_head.py", *common, "--max-hours", 1e-6); assert "time limit at step 1" in out, out[-800:]
        out = run("train_head.py", *common); assert "resumed at step 1" in out and "TRAIN-DONE done" in out and "read twice" in out, out[-1500:]; print([l for l in out.splitlines() if "train records" in l][0])
        assert "scored V2 set 9 of 9" in run("score_sets.py", q, f"{d}/out", "--sets", f"set={d}/set.jsonl", "--weights", f"V1={d}/run", f"V2={d}/run", "--twice", "V2", "--device", "cpu", "--lora-rank", 4, "--lora-from", 2)
        a, c = ([json.loads(l) for l in open(f"{d}/out/{v}/set.jsonl")] for v in ("V1", "V2")); assert len(a) == len(c) == 9 and a != c
    finally: shutil.rmtree(d)
    print("test_twice: ok")


if __name__ == "__main__":
    main(sys.argv[1])
