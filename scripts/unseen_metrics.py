"""Metrics against gold distributions, shared by train_head.py and score_labels.py.

Each row is {"source": str, "probs": {option: p}, "gold": {option: p}}. Accuracy and calibration are measured against the
gold argmax (for LocalLLaMA that is a small teacher's majority vote, so read it as agreement)."""
from collections import defaultdict


def unseen_metrics(rows):
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
        groups[r["source"].split("/")[0] + "/ALL"].append(r)
    for src, rs in sorted(groups.items()):
        n = len(rs)
        pred = [max(r["probs"], key=r["probs"].get) for r in rs]
        lab = [max(r["gold"], key=r["gold"].get) for r in rs]
        conf = [r["probs"][p] for r, p in zip(rs, pred)]
        bins = defaultdict(list)
        for c, p, l in zip(conf, pred, lab):
            bins[min(int(c * 15), 14)].append((c, p == l))
        ece = sum(len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(o for _, o in b) / len(b)) for b in bins.values())
        tv = sum(0.5 * sum(abs(r["probs"].get(k, 0.0) - r["gold"].get(k, 0.0)) for k in set(r["probs"]) | set(r["gold"])) for r in rs) / n
        out[src] = {"n": n, "accuracy": round(sum(p == l for p, l in zip(pred, lab)) / n, 4),
                    "mean_confidence": round(sum(conf) / n, 4), "ece": round(ece, 4), "tv_to_gold": round(tv, 4)}
    return out
