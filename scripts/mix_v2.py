#!/usr/bin/env python3
"""Mix the v2 image records with a replay sample of the v1 text records (whole canonical/aliased groups).

usage: mix_v2.py V1_RECORDS V2_RECORDS OUT_JSONL --replay N [--seed 3]
Keeps about N v1 records (a group is a canonical record and its "-a" aliased copy), then all v2 records, shuffled.
The v1 sample keeps the text path from drifting while the image path trains; v2 ids do not collide with v1 ids.
"""
import argparse, json, random, zlib


def group(rid):
    return rid[:-2] if rid.endswith("-a") else rid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v1"); ap.add_argument("v2"); ap.add_argument("out")
    ap.add_argument("--replay", type=int, default=16000); ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    total = sum(1 for _ in open(a.v1))
    p = min(1.0, a.replay / max(1, total))
    keep = lambda rid: zlib.crc32(f"{a.seed}:{group(rid)}".encode()) % 100000 < p * 100000
    rows, n1 = [], 0
    for line in open(a.v1):
        if keep(json.loads(line)["id"]):
            rows.append(line if line.endswith("\n") else line + "\n"); n1 += 1
    v2 = [l if l.endswith("\n") else l + "\n" for l in open(a.v2)]
    rows += v2
    random.Random(a.seed).shuffle(rows)
    with open(a.out, "w") as f:
        f.writelines(rows)
    print(f"v1 {total} -> {n1} kept, v2 {len(v2)}, total {len(rows)}")


if __name__ == "__main__":
    main()
