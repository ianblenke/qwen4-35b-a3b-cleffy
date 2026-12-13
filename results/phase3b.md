# Phase 3b: continuation of the phase 3 LoRA and head (2026-12-13)

Plan step: the phase 3 run stopped at 0.8 of an epoch with the learning rate at its floor, and Banking77 and AG News were
still short of the bar, so we trained a second 0.8 epoch from the phase 3 weights and scored the result the same way.

## Setup

- Start: phase 3 head and LoRA (rank 256, layers 25 to 39). New batch order (`--order-seed 1`); the held-out slice is the same.
  Learning rate 5e-5 peak for head and LoRA, 100 warmup steps, decaying to a floor, same loss as phase 3 (including the 0.5
  consistency loss), 16,384 padded tokens per step, planned 9,452 steps (0.8 epoch).
- Hardware: one Colab G4, about 2,500 tokens/s, 93 GB, started 2026-12-12 20:07 ET after a first attempt on another runtime
  vanished about 2 hours in (about 1,000 steps lost).
- **What was scored is the saved checkpoint at step 9,064 of 9,452 (95.9%), not the final weights.** The run reached its 16 hour
  cap, but the runtime vanished before I fetched its final weights and evaluation, and the supervisor script had exited when it
  saw the run end instead of fetching. The last checkpoint copy (30-minute checkpoints, copied home every 2 hours) was step
  9,064. The learning rate was already near its floor, so the missing 388 steps would have changed little. Scoring ran on a
  second G4 (no training), with the same evaluator, held-out slice, eval-v2 and unseen sets as phase 3.
- Files in git: `results/phase3b/` (`summary.json`, `evals.jsonl`, `temperatures.json`). Weights stay outside git:
  `joint_head.safetensors` (437 MB, sha256 c56a99d1…) and `lora.safetensors` (460 MB, sha256 cf7bac96…).

## eval-v2 against phase 3 and the teachers

Accuracy in percent, canonical / aliased. Held-out loss on the same slice: phase 3 0.728, phase 3b **0.691**.

| Task | Phase 3 | Phase 3b | Clef-flash | Gap to Clef-flash (3b) | ECE phase 3 / 3b / Clef-flash |
|---|---|---|---|---|---|
| AG News | 84.6 / 84.2 | 85.8 / 85.0 | 88.2 / 88.2 | 2.4 / 3.2 | 0.047 / 0.055 / 0.037 |
| Banking77 | 91.8 / 90.2 | 93.2 / 92.4 | 96.8 / 96.6 | 3.6 / 4.2 | 0.050 / 0.049 / 0.037 |
| CLINC150 + oos | 95.8 / 94.8 | 96.2 / 94.6 | 96.6 / 95.8 | 0.4 / 1.2 | 0.052 / 0.048 / 0.070 |
| Emotion | 55.4 / 55.4 | 54.8 / 55.8 | 57.2 / 57.4 | 2.4 / 1.6 | 0.196 / 0.179 / 0.237 |

NLL improved on Banking77 (0.349 to 0.285 canonical), CLINC150 and Emotion, and was level on AG News (0.432 to 0.439
canonical, 0.459 to 0.455 aliased).

## Unseen sets

| Set | n | Phase 3 acc / ECE | Phase 3b acc / ECE | Clef-flash | Clef |
|---|---|---|---|---|---|
| localllama / all | 2,000 | 73.2 / 0.046 | 72.9 / 0.039 | 70.4 / 0.018 | 72.1 / 0.024 |
| procedural / all | 6,481 | 89.4 / 0.109 | 91.1 / 0.105 | 69.9 / 0.057 | 76.9 / 0.039 |

The procedural caveat from phase 3 still applies: the student trained on gold labels from these task families and the teachers
did not. The localllama set is the fair comparison, and there phase 3b is level with phase 3 and with the teachers.

## Temperature fit (per family, same method as phase 3)

Fitted on the held-out records, applied by family: procedural 0.55, n4ze3m 0.50, Banking77 0.95, CLINC150 0.70 (pooled 0.60,
still harmful). Results are in `results/phase3b/temperatures.json`.

| Source (T) | Slice scored | ECE before | ECE after | Clef-flash ECE |
|---|---|---|---|---|
| procedural (0.55) | unseen procedural, 6,481 | 0.105 | **0.012** | 0.057 |
| Banking77 (0.95) | eval-v2 canonical / aliased | 0.049 / 0.038 | **0.032 / 0.042** | 0.037 / 0.046 |
| CLINC150 (0.70) | eval-v2 canonical / aliased | 0.048 / 0.062 | **0.025 / 0.040** | 0.070 / 0.074 |

As before, one global temperature would make AG News (0.055 to 0.106), Emotion (0.179 to 0.298) and localllama (0.039 to
0.084) worse, so a temperature is per family and AG News, Emotion and localllama stay unscaled.

## Reading

- **Phase 3b is better than phase 3 on the held-out loss (0.728 to 0.691) and on Banking77 (+1.4 / +2.2) and AG News (+1.2 /
  +0.8), level on CLINC150 and Emotion, and level on the real-world unseen set.** Gains from the extra 0.8 epoch are modest.
- **Against the pass bar (within 3 points of the teacher and 0.02 ECE above it):** passes on CLINC150, Emotion and AG News
  canonical (2.4); misses by 0.2 on AG News aliased (3.2) and by 0.6 / 1.2 on Banking77 (3.6 / 4.2). ECE is within 0.02 of
  Clef-flash on every row (largest gap 0.018, AG News). Against the later CLINC150 teacher rescore (98.2 / 98.0) the gap is
  2.0 / 3.4.
- **So the bar is close but not met on Banking77, and aliased AG News is a hair over.** The remaining gaps (0.2 to 1.2 points over the
  line) are small against the noise of a 500-item eval, where one accuracy has a standard error of about 1.6 points, so this
  eval cannot separate them from the bar. A third pass would probably gain less than this one did (my guess: held-out loss
  moved only 0.037 and the learning rate was already near its floor). The decision for you is whether within about 4 points on
  Banking77 is acceptable for the swap or whether to spend more training on it.
- **Model choice is unchanged:** this checkpoint, with per-family temperatures, is the one to serve. Phase 3 weights stay as
  the fallback.
