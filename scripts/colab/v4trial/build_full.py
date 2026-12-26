"""build_full.py REPO: v4's training mix: all broad records, the tool and checklist records, and about 8,000 replayed v1-v3 records (6,000 of them procedural) with their Clef-2 labels.
Run on the workstation after build_broad.py and build_lists.py."""
import json, random, subprocess, sys, zlib
R = sys.argv[1]; T = f"{R}/work/v4/full"; sys.path.insert(0, R + "/scripts")
from mix_v2 import group
old = [(json.loads(l), l) for l in subprocess.run(f"cat {R}/work/label/records.part-* | zcat", shell=True, capture_output=True, text=True, check=True).stdout.splitlines()]
kind = lambda r: "procedural" if r["source"].startswith("procedural/") else "other"; want = {"procedural": 6000, "other": 2000}; n = {k: sum(kind(r) == k for r, _ in old) for k in want}
keep = [(r["id"], l) for r, l in old if zlib.crc32(f"4:{group(r['id'])}".encode()) % 100000 < 100000 * want[kind(r)] / n[kind(r)]]   # whole canonical/aliased groups, as in mix_v2.py
ids = {i for i, _ in keep}; lab = [l for l in open(f"{R}/work/clef2/full/out/clef2.jsonl") if json.loads(l)["id"] in ids]
new = [l.rstrip("\n") for f in ("broad", "lists") for l in open(f"{T}/{f}.jsonl")]; rows = new + [l for _, l in keep]; random.Random(4).shuffle(rows)
assert len({json.loads(l)["id"] for l in rows}) == len(rows)
open(f"{T}/mix.jsonl", "w").write("\n".join(rows) + "\n"); open(f"{T}/labels-replay.jsonl", "w").writelines(lab)
# the memory and speed test: a random slice plus the records that need the most memory (read twice just under the trainer's limit, and the longest read once)
from transformers import AutoTokenizer
sys.path.insert(0, R); from cleffy.model import encode_record; from train_head import readings
tok = AutoTokenizer.from_pretrained(f"{R}/work/v4/tok/tokenizer-compat"); long = []
for l in sorted(rows, key=len)[-3000:]: r = json.loads(l); k = len(encode_record(tok, r["record"]).input_ids); long.append((k * readings(r["id"], k, .8, 12288), l))
top = [l for _, l in sorted(long)[-24:]]; smoke = top + [l for l in rows[:900] if l not in top]; open(f"{T}/smoke.jsonl", "w").write("\n".join(smoke) + "\n"); print("smoke", len(smoke), "longest as read", max(long)[0])
print(len(new), "new +", len(keep), "replay =", len(rows), "records; replay labels", len(lab))
