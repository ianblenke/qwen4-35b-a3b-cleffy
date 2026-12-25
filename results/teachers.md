# Teacher comparison: karpo-decision-31B, Strands Decider v2 31B, KnowLine-35B-A3B (2026-12-24)

Question: is there a better teacher than Clef-2 for the next Cleffy? Each model ran behind its own server on one G4 (96 GB) and answered the
same public test items as `results/clef2.md`: `eval-v2` text (500 items per task, canonical and aliased) and the unseen set (LocalLLaMA 2,000
scored questions, procedural 6,481). No private data. 0 request errors. 22.2 compute units for all three. Code in `scripts/colab/bakeoff/`,
numbers in `results/teachers/` (`scores.txt`, `compare.txt`, `summary.json`), per-item answers in `work/bakeoff/out` (not in git).

| Model | Revision | Licence (card) | 6,398 requests, 4 at a time |
|---|---|---|---|
| MachinePulseAI/karpo-decision-31B | 1058445a | Apache-2.0; training data not disclosed | 1,168 s |
| StrandsAgents/strands-decider-31B-gemma4-v2-2611 | ddaf9e06 | Apache-2.0; gold answers only, rows not published | 1,436 s |
| PelaAI/KnowLine-35B-A3B-Gen1.5 (reads the request twice) | d6e72e51 | Apache-2.0; unnamed "LLM teachers" | 329 s |

## Accuracy % / ECE (canonical; aliased in `scores.txt`)

| Test | Clef-2 | karpo | Strands | KnowLine | Cleffy v1 | Cleffy v3 |
|---|---|---|---|---|---|---|
| Procedural, exact answers (6,481) | 81.8 / 0.075 | **97.3 / 0.003** | 95.4 / 0.008 | 84.8 / 0.029 | 91.1 / 0.105 | 91.6 / 0.073 |
| Banking77 (500) | **97.2 / 0.009** | 92.8 / 0.025 | 91.8 / 0.061 | 91.4 / 0.032 | 93.2 / 0.049 | 94.2 / 0.041 |
| CLINC150 + OOS (500) | **98.8 / 0.007** | 96.2 / 0.021 | 96.4 / 0.029 | 94.6 / 0.021 | 96.2 / 0.048 | 96.6 / 0.040 |
| AG News (500) | 89.0 / 0.045 | 89.0 / 0.078 | 86.8 / 0.058 | 86.8 / 0.065 | 85.8 | 85.8 / 0.081 |
| Emotion (500) | 57.2 / 0.263 | 56.8 / 0.307 | 57.0 / 0.214 | 57.8 / 0.128 | 54.8 | 53.6 / 0.246 |
| LocalLLaMA, labels from a ~4B model (2,000) | 72.9 / 0.030 | 74.8 / 0.081 | 76.0 / 0.034 | 78.8 / 0.141 | 72.9 / 0.039 | 73.2 / 0.024 |

Public Decision Index sample (3,509 questions, same items for all, HLE and BRIGHT left out; karpo and KnowLine from their published answers,
Strands from our run): karpo 77.2, Strands 75.2, KnowLine 73.5, Cleffy v1 33.7 as deployed (47.1 on requests that fit its 2,048 tokens).

## Reading (paired exact sign tests on the same items)

- **Procedural is the only test here with exact, rule-computed answers.** karpo and Strands beat Clef-2 by 15.5 and 13.6 points (p < 1e-170);
  karpo beats Strands (225 against 102, p = 9e-12). The set is public, so either may have trained on these families.
- **Clef-2 is better on long option lists:** Banking77 by 4.4 to 5.8 points and CLINC150 by 2.4 to 4.2 (all p < 0.003). The three new models are about level
  with Cleffy there. Clef-2 may have trained on these public sets.
- **LocalLLaMA cannot rank teachers.** Its labels come from an unnamed ~4B model, so the row measures agreement with that model, not correctness.
  `results/clef2.md` calls it the fairest comparison; that is too strong. KnowLine's lead there is real as agreement (p < 0.004 against each)
  and comes with confidence 14 points too low.
- AG News and Emotion: no model differs from Clef-2 beyond noise.
- **Averaging teachers is not worth the cost:** karpo + Strands gives 98.1 on procedural (karpo alone 97.3) but does not close the gap to Clef-2 on long lists, and
  karpo + Strands + KnowLine gives 78.2 on the Decision Index sample against 77.2 for karpo alone.

## Checks

- Colab sets `UV_SYSTEM_PYTHON`, so on the first run karpo and Strands were installed into the system Python instead of their own environments
  and KnowLine failed to install. Fixed in `job.sh`; KnowLine then ran in its own environment. Strands: our run matches its published per-benchmark
  accuracy (mean difference 0.01 points, mean absolute 2.4, over 35 benchmarks of about 100 items). karpo: exact pinned packages, but Python 3.13 instead of 3.12, and no
  comparison of our run with its published answers.
- Clef-2's row is recomputed from its saved answers with the same script and equals `results/clef2.md`.

## What it means for the next Cleffy

- karpo is the best single teacher for new, broad rows. Strands is the alternative when a disclosed recipe matters more than two points.
- Keep the existing Clef-2 labels on the Banking77 and CLINC150 rows; nothing needs relabelling there.
- A better teacher alone is unlikely to be enough: v3 swapped its teacher for Clef-2 on the same rows and accuracy did not move
  (`results/v3.md`). Breadth of data comes first, and rows with known answers need no teacher at all. Strands reached its score without one.
- Not tested: whether soft labels from karpo add anything over known answers alone. A small two-arm run would settle that before a full v4.
