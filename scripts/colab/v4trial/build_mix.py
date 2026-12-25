"""build_mix.py REPO: the two arms' shared records and the labels of the replay records. Run on the workstation, once."""
import json, random, subprocess, sys, zlib
R = sys.argv[1]; T = f"{R}/work/v4/trial"; sys.path.insert(0, R + "/scripts")
from mix_v2 import group
old = subprocess.run(f"cat {R}/work/label/records.part-* | zcat", shell=True, capture_output=True, text=True, check=True).stdout.splitlines()
p = 2000 / len(old); keep = [l for l in old if zlib.crc32(f"4:{group(json.loads(l)['id'])}".encode()) % 100000 < p * 100000]   # whole canonical/aliased groups, as in mix_v2.py
ids = {json.loads(l)["id"] for l in keep}; lab = [l for l in open(f"{R}/work/clef2/full/out/clef2.jsonl") if json.loads(l)["id"] in ids]
broad = [l.rstrip("\n") for l in open(f"{T}/broad.jsonl")]; rows = broad + keep; random.Random(4).shuffle(rows)
assert len({json.loads(l)["id"] for l in rows}) == len(rows)
open(f"{T}/mix.jsonl", "w").write("\n".join(rows) + "\n"); open(f"{T}/labels-replay.jsonl", "w").writelines(lab)
print(len(broad), "broad +", len(keep), "replay; replay labels", len(lab))
