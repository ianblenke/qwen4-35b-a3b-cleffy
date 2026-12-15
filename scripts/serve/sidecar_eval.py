"""Scores eval-v2 items through a llama.cpp server (backbone with the Cleffy LoRA, final hidden states per token) plus the
Cleffy head run here on CPU, and compares with the Hugging Face scores saved in probs.jsonl (same items, same variants).

usage: python sidecar_eval.py SERVER_URL EVAL_JSONL HEAD_DIR LM_HEAD_ROWS.pt PROBS_JSONL N [TOKENIZER_DIR]
  LM_HEAD_ROWS.pt: the lm_head.weight matrix of the base model (bf16 [vocab, 2048]); the head reads its rows for the lexical part.
"""
import json, sys, time, urllib.request
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import torch
from transformers import AutoTokenizer
from cleffy.model import collate_records, encode_record, load_head
from cleffy.model import _RowCast

url, eval_path, head_dir, lm_path, probs_path, n = sys.argv[1:7]
tok_dir = sys.argv[7] if len(sys.argv) > 7 else "models/qwen4"
n = int(n)
tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
head = load_head(head_dir, device="cpu").float().eval()
lm = torch.load(lm_path, map_location="cpu")
all_items = [json.loads(l) for l in open(eval_path)]
task = all_items[0]["task"]
hf_rows = [r for r in map(json.loads, open(probs_path)) if r["set"] == "eval" and r["task"] == task]
# probs.jsonl lists the items of a task in the evaluator's order: stable sort by token count (batches_by_budget)
encs = [encode_record(tok, it["record"]) for it in all_items]
order = sorted(range(len(all_items)), key=lambda i: len(encs[i].input_ids))
ref_of = {item: hf_rows[pos] for pos, item in enumerate(order)}
assert all(ref_of[i]["label"] == all_items[i]["label"] and ref_of[i]["variant"] == all_items[i]["variant"] for i in range(len(all_items))), "order mismatch"
items = all_items[:n]


def hidden(ids):
    # llama.cpp /embedding with --pooling none: one vector per token
    body = json.dumps({"content": ids, "lora": [{"id": 0, "scale": 1.0}]}).encode()   # per-request LoRA: the server keeps it at scale 0 for chat
    req = urllib.request.Request(url + "/embedding", body, {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=600))
    return torch.tensor(out[0]["embedding"])


agree = both_ok = 0; maxdiff = []
for i, it in enumerate(items):
    enc = encs[i]
    h = hidden(enc.input_ids)
    if i == 0:
        print("hidden shape", tuple(h.shape), "tokens", len(enc.input_ids), flush=True)
    batch = collate_records([enc], tok.pad_token_id, torch.device("cpu"))
    with torch.no_grad():
        lg = head(h.unsqueeze(0).float(), batch["input_ids"], batch["attention_mask"], batch["records"], _RowCast(lm, torch.float32))
    probs = dict(zip(enc.questions[0].option_ids, lg[0][0].float().softmax(-1).tolist()))
    pred = max(probs, key=probs.get)
    ref = ref_of[i]["probs"]; rpred = max(ref, key=ref.get)
    agree += pred == rpred; both_ok += (pred == it["label"])
    maxdiff.append(max(abs(probs[k] - ref[k]) for k in ref))
    print(i, it["variant"], "pred", pred == it["label"], "ref", rpred == it["label"], "maxdiff %.4f" % maxdiff[-1], flush=True)
print(f"items {len(items)} sidecar acc {both_ok / len(items):.3f} agree-with-HF {agree / len(items):.3f} mean|maxdiff| {sum(maxdiff) / len(maxdiff):.4f}")
