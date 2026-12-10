#!/usr/bin/env python3
"""Build the phase-0 evaluation set: fixed samples of public classification test splits as Clef records.

Each item becomes one record with the text as `state` and one `choice` question over the task's labels.
Two variants per item:
  canonical  option ids are the dataset's label names
  aliased    option ids are neutral ("opt_07"), shuffled per item; the label name moves into the description.
             A model that reads the descriptions should score the same; a drop means it leans on the option id.

usage: build_eval.py OUT_DIR [--n 500] [--seed 1234]
Writes OUT_DIR/<task>.jsonl, one line per item: {"id", "task", "variant", "record", "label"} where "label" is the
correct option id in that variant. Licences: docs/datasets.md (AG News and Emotion are evaluation-only and their
items are never published).
"""
import argparse, json, os, random

import datasets

TASKS = {
    "ag_news": dict(path="fancyzhx/ag_news", config=None, split="test", text="text", label="label",
                    instructions="What is the topic of this news article?"),
    "banking77": dict(path="PolyAI/banking77", config=None, split="test", text="text", label="label",
                      instructions="Which banking request does this customer message make?"),
    "clinc150": dict(path="clinc/clinc_oos", config="plus", split="test", text="text", label="intent",
                     instructions="Which intent does this user utterance express? Choose the out-of-scope option if none of the listed intents applies.",
                     descriptions={"oos": "out of scope: none of the listed intents applies"}),
    "emotion": dict(path="dair-ai/emotion", config="split", split="test", text="text", label="label",
                    instructions="Which emotion does this text express?"),
}


def readable(name: str, overrides: dict | None = None) -> str:
    return (overrides or {}).get(name, name.replace("_", " "))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for task, t in TASKS.items():
        ds = datasets.load_dataset(t["path"], t["config"], split=t["split"])
        names = ds.features[t["label"]].names
        rng = random.Random(f"{a.seed}-{task}")
        idx = rng.sample(range(len(ds)), min(a.n, len(ds)))
        with open(f"{a.out}/{task}.jsonl", "w") as f:
            for i in idx:
                row = ds[i]
                gold = names[row[t["label"]]]
                canonical = {"state": row[t["text"]], "questions": {"label": {
                    "type": "choice", "instructions": t["instructions"],
                    "criteria": {n: readable(n, t.get("descriptions")) for n in names}}}}
                f.write(json.dumps({"id": f"{task}-{i}", "task": task, "variant": "canonical",
                                    "record": canonical, "label": gold}) + "\n")
                order = names[:]
                rng.shuffle(order)
                alias = {n: f"opt_{k:03d}" for k, n in enumerate(order)}
                aliased = {"state": row[t["text"]], "questions": {"label": {
                    "type": "choice", "instructions": t["instructions"],
                    "criteria": {alias[n]: readable(n, t.get("descriptions")) for n in names}}}}
                f.write(json.dumps({"id": f"{task}-{i}", "task": task, "variant": "aliased",
                                    "record": aliased, "label": alias[gold]}) + "\n")
        print(task, len(idx), "items x 2 variants,", len(names), "labels")


if __name__ == "__main__":
    main()
