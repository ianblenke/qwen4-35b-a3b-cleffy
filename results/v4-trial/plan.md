# v4 trial plan (2026-12-25) - data built, card NOT started, waiting for the go-ahead on cost

Question: does broad data help, and does karpo add anything over known answers alone?
- Start: v3 weights. Two arms on the same records: A known answers only; B known answers + karpo's probabilities (existing KL term).
- Records: `trial/broad.jsonl` 30,000 (341 sources, cap 110 each, commercial-use only, about 11M tokens) + about 3,000 replay records from the v3 text set with their
  Clef-2 labels in both arms (about 3.3M tokens). Built by `scripts/build_broad.py`; sources behind any of our tests are skipped, plus records sharing a 13-word run with a test item.
- Tests: Decision Index sample (3,509), `trial/broad-heldout.jsonl` (1,964 records from source families never trained on), eval-v2, unseen. Models: v3 unchanged, A, B.
- Pass marks, fixed before the run: broad data helps if A beats v3 on index questions (paired sign test p < 0.01) and loses no more than 1 point on eval-v2 and procedural.
  karpo helps if B beats A on index + held-out questions together (paired, p < 0.05); otherwise v4 uses known answers only.
- Cost at 12.35 units/h: setup 0.3 h, karpo labels 0.9 h, two arms 2 x 1.7 h (v3 trained at 2,496 tokens/s), scoring 1.3 h = about 6 h = 75 units. Hard stop at 90 units (7.3 h backstop).
- To write before the start: job script for the runtime, an index scorer that runs Cleffy in torch, launcher (queue, upload, fetch, stop) from `scripts/colab/bakeoff` and `v3score`.

## Amendment, written 2026-12-25 12:45 EST while arm B was still training and before any B result existed
- Result of the first mark as written: **A fails it.** Counting index questions one by one, v3 72.6 -> A 68.5 (1,129 against 552, p = 1e-45), and procedural loses 1.3 points (limit 1).
- The question count was a bad unit: ACOS alone supplies 5,835 of the 13,999 questions (about 58 yes/no candidates per request, 28 truly yes in all; v3 says yes 2,003 times, A 2,650) and
  causes the whole loss (-639 of -577 net). With each of the 35 benchmarks counted equally A is +1.5 points (95% interval +0.6 to +2.4, requests resampled); the kit's index goes 49.6 -> 52.7.
- For B against A, decided now: main measure = B minus A with every index benchmark and every held-out source counted equally, 95% interval from resampling requests.
  karpo helps if the interval is above 0 and procedural and eval-v2 do not fall by more than 1 point against A. The old question-by-question test is still reported.
