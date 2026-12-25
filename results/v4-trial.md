# v4 trial: broad known-answer data, with and without karpo's labels (2026-12-25)

Two arms from the v3 weights on the same 28,971 records (27,000 broad ones from 341 tasksource sources marked for commercial use, 1,971 replayed v1-v3 records), one epoch, 2,018 steps:
**A** learns the known answers only; **B** also gets karpo-decision-31B's probabilities (KL weight 1.0). One G4, 80.3 compute units. Plan, pass marks and the amendment made before B was scored:
`results/v4-trial/plan.md`. Code: `scripts/build_broad.py`, `scripts/score_sets.py`, `scripts/colab/v4trial/`. The v3 row reproduces `results/v3.md`.

| | v3 | A | B |
|---|---|---|---|
| Decision Index sample, kit score (3,509 requests, no HLE or BRIGHT) | 49.6 | **52.7** | 52.5 |
| Source families never trained on, % right / ECE (2,377 questions) | 76.3 / 0.066 | **80.3 / 0.040** | 79.6 / 0.018 |
| Procedural (6,110 with one answer) | **91.7 / 0.069** | 90.4 / 0.061 | 90.5 / 0.060 |
| Banking77 / CLINC150 (both variants) | 93.2 / 96.5 (`results/v3.md`) | 92.7 / 95.8 | 92.9 / 95.7 |
| AG News / Emotion | 85.5 / 54.5 | 85.9 / 55.5 | 86.4 / 55.4 |
| Every index benchmark counted equally, against v3 | | +1.5 (0.6 to 2.4) | +1.9 (1.0 to 2.8) |
| Every held-out source counted equally, against v3 | | +4.1 (2.9 to 5.4) | +3.5 (2.2 to 4.7) |

## Verdict
- **Broad data helps, modestly.** As first written, the pass mark fails for A: question by question the index falls 4.1 points and procedural loses 1.3 (limit 1). The first part is one benchmark (ACOS, 5,835 of
  13,999 questions); with benchmarks counted equally both arms beat v3. The procedural loss is real (p = 5e-8); only about 2,000 old records were replayed.
- **karpo's labels do not help.** Main measure, fixed before B was scored: B minus A = -0.18 points (-0.64 to +0.28) over 75 groups. The old question-by-question count favours B by 4.1 points, all of it ACOS.
  B is better calibrated on held-out sources (0.018 against 0.040) and worse on agreement with LocalLLaMA's labels (-1.2). v4 should use known answers only, and needs no labelling run.
- **Still far behind:** KnowLine-35B-A3B, the same size, scores 73.5 on this sample. Not tested here: more rows, more steps, adapting more of the model, reading the request twice.

## Weak spots seen
- Lists that are nearly all "no": 28 of ACOS's 5,835 candidates are true; v3 says yes 2,003 times, A 2,650, B 2,068. No training source looks like this.
- Tool choice may have slipped (BFCL whole requests 81 -> 75 of 100, p = 0.07; all five tool benchmarks 60.0 -> 58.2%, p = 0.12). The broad set holds almost no tool calls.
- The served 2,048-token limit costs more than anything trained here: v3 reads the whole sample at 49.6, while v1 as deployed scored 33.7, mostly from refused requests.
