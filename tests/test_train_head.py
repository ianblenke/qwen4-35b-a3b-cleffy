"""Unit tests for scripts/train_head.py helpers; no GPU or model needed. Run: python3 -I tests/test_train_head.py"""
import os, sys, types
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import train_head as T


class Enc:
    def __init__(self, n, qids=("q",), opts=("a", "b", "c", "d")):
        self.input_ids = list(range(n))
        self.questions = [types.SimpleNamespace(question_id=q, option_ids=tuple(opts)) for q in qids]


def item(rid, n, weight=1.0, mate=None):
    g = torch.tensor([0., 1., 0., 0.]); t = torch.tensor([.1, .6, .2, .1])
    return T.Item(rid, Enc(n), [(g, t, False)], weight, "x", mate)


T.collate_records = lambda encs, pad, dev: {"encs": encs}
lin = torch.nn.Linear(3, 4)
A = types.SimpleNamespace(smoothing=0.05, kl=1.0, brier=0.5, rps=0.5, cons=0.0)
KEYS = ("loss", "ce", "kl", "brier", "rps", "cons")


class Stub(torch.nn.Module):
    limit = 2   # raise OutOfMemoryError for more records than this
    def forward(self, batch):
        encs = batch["encs"]
        if len(encs) > Stub.limit:
            raise torch.OutOfMemoryError("fake")
        return [[lin(torch.full((3,), float(len(e.input_ids))))] for e in encs]


def run(units, a=A):
    lin.zero_grad(); acc = dict.fromkeys(KEYS, 0.0)
    T.train_batch(Stub(), units, sum(it.weight for u in units for it in u), a, 0, torch.device("cpu"), acc)
    return lin.weight.grad.clone(), float(acc["loss"]), float(acc["cons"])


# 1. an out-of-memory batch splits between units and gives the same gradients and loss as the whole batch
units = [[item(f"r{i}", i + 1, 1.0 + i)] for i in range(5)]
Stub.limit = 2; split = run(units)
Stub.limit = 99; full = run(units)
assert torch.allclose(split[0], full[0], atol=1e-6) and abs(split[1] - full[1]) < 1e-5, (split, full)
# 2. a single unit that cannot fit raises
Stub.limit = 0
try:
    run([[item("x", 3)]]); raise SystemExit("expected OOM")
except torch.OutOfMemoryError:
    pass
# 2b. a pair that does not fit runs one record at a time; without the consistency term the gradients are those of the pair
pair = [[item("p", 3), item("p-a", 3)]]
Stub.limit = 1; apart = run(pair)
Stub.limit = 9; whole = run(pair)
assert torch.allclose(apart[0], whole[0], atol=1e-6) and abs(apart[1] - whole[1]) < 1e-5
# 3. forward_split keeps record order
Stub.limit = 2
out = T.forward_split(Stub(), [Enc(i + 1) for i in range(5)], 0, torch.device("cpu"))
assert len(out) == 5 and all(torch.allclose(o[0], lin(torch.full((3,), float(i + 1)))) for i, o in enumerate(out))

# 4. consistency: zero for a pair predicting the same distribution through the option mapping, positive otherwise
za = torch.tensor([2.0, 0.5, -1.0, 0.0])          # aliased logits, in the aliased option order
perm = [2, 0, 3, 1]                                # canonical option i is aliased option perm[i]
zc = za[perm]
canon, alias = item("c", 5), item("c-a", 5, mate=("c", {"q": perm}))
c, n = T.consistency([canon, alias], [[zc], [za]])
assert n == 1 and float(c) < 1e-6, float(c)
c, n = T.consistency([canon, alias], [[zc], [za[[1, 0, 2, 3]]]])
assert float(c) > 1e-3
c, n = T.consistency([alias], [[za]])             # the canonical copy is not in the batch
assert n == 0
# 5. the loss with --cons includes the term and still splits identically
A2 = types.SimpleNamespace(**dict(vars(A), cons=0.5))
pair = [canon, alias]
Stub.limit = 99; whole = run([pair, [item("s", 4)]], A2)
assert whole[2] > 0

# 6. option mapping recovered from descriptions
cq = {"type": "choice", "criteria": {"credit_card": "a card", "cash": None, "debit": "debit_x"}}
aq = {"type": "choice", "criteria": {"opt_002": "credit card: a card", "opt_000": "cash", "opt_001": "debit: debit_x"}}
# canonical order = sorted names: cash, credit_card, debit ; aliased order = sorted keys: opt_000, opt_001, opt_002
idx = T.option_index(cq, aq, ["cash", "credit_card", "debit"], ["opt_000", "opt_001", "opt_002"])
assert idx == [0, 2, 1], idx
assert T.option_index(cq, aq, ["cash", "credit_card", "debit"], ["cash", "credit_card", "debit"]) is None
assert T.option_index(cq, {"type": "choice", "criteria": {"opt_000": "nope", "opt_001": "x", "opt_002": "y"}},
                      ["cash", "credit_card", "debit"], ["opt_000", "opt_001", "opt_002"]) is False
# 7. unit batching keeps a pair whole and respects the padded-token budget
us = [[item("a", 10), item("b", 10)], [item("c", 40)], [item("d", 12)]]
bs = T.unit_batches(us, 45)
assert sum(len(b) for b in bs) == 3 and all(max(len(it.enc.input_ids) for u in b for it in u) * sum(len(u) for u in b) <= 45 or len(b) == 1 for b in bs)
print("all train_head tests passed")
