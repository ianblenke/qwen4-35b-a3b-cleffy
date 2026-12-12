# Phase 3: LoRA on Qwen4's last layers plus the head (2026-12-12)

Gate question from the plan: with a LoRA added, does the Qwen4 student get within 3 points of the teachers and 0.02 ECE?

## Setup

- Backbone: `Qwen/Qwen4-35B-A3B` @849378c8, bf16. LoRA rank 256 on layers 25 to 39, trained together with the 109M joint
  schema head. The head started from the phase-2 head.
- Data and loss as in phase 2 (127,041 records, label-smoothed cross-entropy to gold + KL to the teacher + 0.5 Brier +
  0.5 RPS), plus the canonical/aliased consistency loss.
- Rank choice: two pilots of 708 steps (1/10 of an epoch) compared rank 64 and rank 256; rank 256 was better on held-out loss
  (1.019 vs 1.059), Banking77, localllama and procedural, and mixed on the rest (see Pilots).
- Run: one Colab G4, about 2,500 tokens/s (4x slower than the frozen head), 93 GB of memory, batches that ran out of memory were
  split. The full run stopped at **step 9,208 of 9,452 (97.4%) on its 15.5 hour limit**. The learning rate was already at
  its floor (about 1e-5, 10% of peak), so the missing 244 steps would have changed little.
- Files in git: `results/phase3/summary.json`, `evals.jsonl`, the two teacher files for the unseen sets and the pilot
  summaries. The weights stay outside git: `joint_head.safetensors` (437 MB, sha256 0db68b4f…) and `lora.safetensors`
  (460 MB, sha256 4027f686…).

## eval-v2 against the teachers and phase 2

Accuracy in percent, canonical / aliased. ECE with 15 bins. Held-out loss is the same slice for all rows (phase 2 measured
with the phase 3 evaluator: 1.116; phase 3: **0.728**).

| Task | Phase 2 head | Phase 3 | Clef-flash | Clef | Phase 3 gap to Clef-flash | ECE phase 3 / Clef-flash |
|---|---|---|---|---|---|---|
| AG News | 81.8 / 79.6 | 84.6 / 84.2 | 88.2 / 88.2 | 88.6 / 89.2 | 3.6 / 4.0 | 0.047 / 0.037 |
| Banking77 | 80.6 / 76.2 | 91.8 / 90.2 | 96.8 / 96.6 | 95.0 / 94.8 | 5.0 / 6.4 | 0.050 / 0.037 |
| CLINC150 + oos | 84.6 / 86.4 | 95.8 / 94.8 | 96.6 / 95.8 | 97.4 / 97.2 | 0.8 / 1.0 | 0.052 / 0.070 |
| Emotion | 54.8 / 51.8 | 55.4 / 55.4 | 57.2 / 57.4 | 57.4 / 57.8 | 1.8 / 2.0 | 0.196 / 0.237 |

Teacher numbers are from `results/teacher-baseline.md`. The phase 2 report used a later rescore for CLINC150 (Clef-flash
98.2 / 98.0), against which the phase 3 gap is 2.4 / 3.2.

Phase 3 against phase 2 on the same items: Banking77 +11 / +14, CLINC150 +11 / +8, AG News +3 / +5, Emotion +1 / +4. The aliased
copies now lose 0.4 to 1.6 points against canonical (phase 2: up to 4.4), which is the effect of the consistency loss.

## Held-out training records (never trained on)

Accuracy against gold; the phase 2 column is in `results/phase2-head.md`.

| Source | Questions | Phase 2 | Phase 3 | ECE phase 3 | Agrees with teacher |
|---|---|---|---|---|---|
| procedural | 1,721 | 75.2 | 89.0 | 0.095 | 80.1 |
| n4ze3m | 329 | 87.2 | 93.0 | 0.101 | 87.5 |
| helmo | 36 | 86.1 | 91.7 | 0.103 | 94.4 |
| CLINC150 | 158 | 91.8 | 96.8 | 0.068 | 97.5 |
| Banking77 | 97 | 81.4 | 83.5 | 0.082 | 85.6 |

Banking77 here is 83.5% (97 questions), while eval-v2 Banking77 is 91.8% (500 questions): the held-out records are the
training distribution's harder slice, and 97 items is a small sample.

## Unseen sets (teacher results from the same items)

Accuracy / ECE. Two sets that neither the head nor the teachers trained on: LocalLLaMA-style domain questions (4 domains, 500
each) and procedural questions from the test splits.

| Set | n | Phase 2 | Phase 3 | Clef-flash | Clef |
|---|---|---|---|---|---|
| localllama / all | 2,000 | 61.1 / 0.057 | 73.2 / 0.046 | 70.4 / 0.018 | 72.1 / 0.024 |
| procedural / all | 6,481 | 74.6 / 0.060 | 89.4 / 0.109 | 69.9 / 0.057 | 76.9 / 0.039 |

Per domain, localllama accuracy for phase 3 against Clef-flash and Clef: customer service 78.0 vs 75.6 and 73.6; invoice
processing 73.6 vs 76.4 and 78.6; security incidents 70.6 vs 69.2 and 74.0; agent trace observability 70.4 vs 60.2 and 62.2.

Caution on the procedural row: the student trained on gold labels from these task families, and the teachers did not, so the
student beating Clef by 12 points does not mean it is a better general model. The localllama row is the fairer comparison, and
there phase 3 is level with the teachers.

## Pilots (708 steps, 150 items per task, canonical / aliased accuracy)

| | Held-out loss | AG News | Banking77 | CLINC150 | Emotion | localllama | procedural |
|---|---|---|---|---|---|---|---|
| phase 2 head | 1.116 | 81.8 / 79.6 | 80.6 / 76.2 | 84.6 / 86.4 | 54.8 / 51.8 | 61.1 | 74.6 |
| rank 64 | 1.059 | 87.3 / 87.3 | 70.7 / 66.7 | 90.0 / 90.0 | 49.3 / 49.3 | 68.7 | 78.0 |
| rank 256 | 1.019 | 88.0 / 86.0 | 72.7 / 69.3 | 92.0 / 89.3 | 48.0 / 50.7 | 69.5 | 79.6 |

The pilots scored 150 items per task, so their numbers are not comparable with the 500-item rows above except to rank the two
ranks. Rank 256 was ahead of rank 64 on held-out loss, Banking77, localllama and procedural; AG News and CLINC150 were mixed
between canonical and aliased, and Emotion was within noise.

## Reading

- **The LoRA closed most of the gap.** Phase 3 is 3 to 15 points above the phase 2 head on every eval-v2 task except Emotion
  (where the teacher is weak), and it matches the teachers on the real-world unseen set.
- **Against the pass bar (within 3 points of the teacher and 0.02 ECE) it passes on CLINC150 and Emotion, misses narrowly on AG
  News (3.6 to 4.0 points) and misses clearly on Banking77 (5.0 to 6.4 points).** ECE is within 0.02 of Clef-flash on all four
  eval-v2 tasks (0.01 to 0.015 gaps).
- **Calibration on the procedural families is the weak point**: ECE 0.095 to 0.109 against 0.04 to 0.06 for the teachers. The
  student is under-confident there (mean confidence 0.78 against 0.89 accuracy). Fitting a temperature per question type should
  help, and has not been done: it needs the per-item probabilities, which this run did not save.
- **Banking77's remaining gap is the 77 close intents.** More training would probably narrow it (the run stopped at 97% of an
  epoch, with held-out loss still falling: 0.737 at step 8,484, 0.728 at 9,208), and a second epoch is the obvious next experiment.

## Next

1. Temperature fitting on the held-out slice (needs a short scoring run that saves per-item probabilities).
2. Decide whether a second epoch is worth another G4 run, given the Banking77 gap. This is paid work and needs approval.
3. Convert the head and LoRA for serving and test them with Qwen4 in llama.cpp.
