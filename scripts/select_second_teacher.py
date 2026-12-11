#!/usr/bin/env python3
"""Pick the records the larger teacher (Clef) relabels after the Clef-flash pass.

usage: select_second_teacher.py RECORDS_JSONL FLASH_JSONL OUT_IDS [--threshold 0.6] [--max 20000] [--seed 1234]

Selected: any question where Clef-flash's top probability is under --threshold, and every CLINC150 record whose gold
answer or Clef-flash answer is the out-of-scope option (Clef-flash's weak spot in the phase-0 baseline).
If more than --max qualify, out-of-scope records are kept first and the rest sampled.
"""
import argparse, json, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records"); ap.add_argument("flash"); ap.add_argument("out")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--max", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    oos_ids = {}
    with open(a.records) as f:
        for line in f:
            r = json.loads(line)
            if r["source"] == "clinc150":
                crit = r["record"]["questions"]["intent"]["criteria"]
                oos_ids[r["id"]] = next(k for k, v in crit.items() if k == "oos" or v.startswith("out of scope"))
    gold_oos = set()
    with open(a.records) as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in oos_ids and r["gold"]["intent"][oos_ids[r["id"]]] == 1.0:
                gold_oos.add(r["id"])
    oos, unsure = set(gold_oos), set()
    with open(a.flash) as f:
        for line in f:
            r = json.loads(line)
            tops = {q: max(p, key=p.get) for q, p in r["probs"].items()}
            if r["id"] in oos_ids and tops["intent"] == oos_ids[r["id"]]:
                oos.add(r["id"])
            if any(p[tops[q]] < a.threshold for q, p in r["probs"].items()):
                unsure.add(r["id"])
    rest = sorted(unsure - oos)
    random.Random(a.seed).shuffle(rest)
    pick = sorted(oos)[: a.max] + rest[: max(0, a.max - len(oos))]
    open(a.out, "w").write("\n".join(sorted(pick)) + "\n")
    print(f"out-of-scope {len(oos)}, unsure {len(unsure)} (threshold {a.threshold}), selected {len(pick)}")


if __name__ == "__main__":
    main()
