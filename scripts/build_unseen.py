#!/usr/bin/env python3
"""Build the unseen evaluation file: records the teachers and students never trained on, in build_train.py's format.

usage: build_unseen.py DATA_DIR OUT_JSONL [--procedural 2000] [--seed 0]
DATA_DIR is the dl_data.sh download folder. Sources:
  localllama/<workflow>: all 400 test cases of LocalLLaMA/typed-decisions (Apache-2.0). Their gold is a different, small
      teacher's vote distribution, so this measures agreement with a third party, not correctness.
  procedural/<task>: a stratified sample of the procedural-typed-decisions test split (Apache-2.0), exact rule gold.
The training set draws from the procedural train split only, and from no LocalLLaMA split.
"""
import argparse, glob, json, random
from collections import defaultdict

import pandas as pd

from build_train import J, check


def gold_of(q, a):
    if q["type"] == "noul":
        return {"true": float(a["noul"]), "false": 1 - float(a["noul"])}
    return {str(k): float(v) for k, v in a["probabilities"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--procedural", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng, n = random.Random(a.seed), 0
    with open(a.out, "w") as f:
        ll = pd.read_parquet(glob.glob(f"{a.data}/localllama/all/test-*.parquet")[0])
        for _, r in ll.iterrows():
            qs, gold = J(r.questions), J(r.gold)
            rec = check({"id": f"unseen-ll-{r.id}", "source": f"localllama/{r.workflow}", "variant": "canonical",
                         "weight": 1.0, "record": {"state": J(r.state), "questions": qs},
                         "gold": {qid: gold_of(q, gold[qid]) for qid, q in qs.items()}})
            f.write(json.dumps(rec) + "\n"); n += 1
        df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{a.data}/procedural/all/test-*.parquet"))])
        by_task = defaultdict(list)
        for i, t in enumerate(df.task):
            by_task[t].append(i)
        per = a.procedural // len(by_task)
        for t in sorted(by_task):
            for i in sorted(rng.sample(by_task[t], min(per, len(by_task[t])))):
                r = df.iloc[i]
                qs, ans = J(r.questions), J(r.answers)
                rec = check({"id": f"unseen-proc-{r.id}", "source": f"procedural/{r.task}", "variant": "canonical",
                             "weight": 1.0, "record": {"state": r.state, "questions": qs},
                             "gold": {qid: gold_of(q, ans[qid]) for qid, q in qs.items()}})
                f.write(json.dumps(rec) + "\n"); n += 1
    print(f"wrote {n} records to {a.out}")


if __name__ == "__main__":
    main()
