# Phase 2: a new head on frozen Qwen4-35B-A3B (2026-12-11)

Gate question from the plan: how far does a new joint schema head get on frozen Qwen4 features, and so what must the
adapter add?

## Setup

- Backbone: `Qwen/Qwen4-35B-A3B` @849378c8, bf16, frozen. Only the head trains: Clef's head design (width 1024, 2
  evidence-routing layers, 4 decoder layers, 16 heads) resized to Qwen4's 2048 hidden size, 109M parameters, fp32.
- Prompt: Qwen4's own chat format with thinking off. Record text is tokenized with special tokens split.
- Data: the phase-1 set (127,041 records), 2% of canonical/aliased groups held out (1,721 procedural questions and
  about 600 others scored). Targets: Clef's distribution where Clef labelled the record (all procedural and the 20,000
  hard ones), Clef-flash's elsewhere, plus the gold labels.
- Loss: label-smoothed cross-entropy to gold (0.05) + KL to the teacher + 0.5 Brier + 0.5 RPS (score questions).
  AdamW, peak learning rate 3e-4, 200 warm-up steps, cosine to 10%, one epoch of 5,516 steps at 32,768 padded tokens.
- Speed: about 9,800 tokens/s on one G4; about 5.5 hours of training in two segments plus a 20-minute final evaluation.
  The first segment stopped at step ~2,350 with a CUDA out-of-memory error in Qwen4's attention indexer on one long
  batch. The trainer now splits such a batch and accumulates its gradients (f6d0151), and resumed from the step-2,200
  checkpoint.
- Files: `results/phase2/summary.json` and `evals.jsonl`. The head (`joint_head.safetensors`, 437 MB, sha256 773c5bdf…)
  stays outside git.

## eval-v2 against the teachers

Accuracy and macro-F1 in percent; ECE with 15 bins; NLL is the mean negative log-probability of the gold label.
Teacher rows are Clef-flash (phase-0 baseline; CLINC150 from the eval-v2 rescore).

| Task | Model | Variant | Acc | Macro-F1 | Conf | ECE | NLL |
|---|---|---|---|---|---|---|---|
| AG News | Qwen4 head | canonical | 81.8 | 82.2 | 86.3 | 0.072 | 0.611 |
| | | aliased | 79.6 | 80.3 | 80.3 | 0.055 | 0.554 |
| | Clef-flash | canonical / aliased | 88.2 / 88.2 | 88.5 / 88.5 | 88.5 / 87.2 | 0.037 / 0.040 | 0.352 / 0.369 |
| Banking77 | Qwen4 head | canonical | 80.6 | 79.5 | 74.6 | 0.064 | 0.776 |
| | | aliased | 76.2 | 75.0 | 71.4 | 0.061 | 0.908 |
| | Clef-flash | canonical / aliased | 96.8 / 96.6 | 96.7 / 96.4 | 93.1 / 92.3 | 0.037 / 0.046 | 0.192 / 0.186 |
| CLINC150 + oos | Qwen4 head | canonical | 84.6 | 85.6 | 75.5 | 0.108 | 0.760 |
| | | aliased | 86.4 | 86.9 | 75.7 | 0.109 | 0.669 |
| | Clef-flash | canonical / aliased | 98.2 / 98.0 | 98.7 / 98.6 | 94.8 / 93.2 | 0.040 / 0.057 | 0.106 / 0.120 |
| Emotion | Qwen4 head | canonical | 54.8 | 42.2 | 83.1 | 0.283 | 1.871 |
| | | aliased | 51.8 | 41.1 | 78.6 | 0.268 | 1.674 |
| | Clef-flash | canonical / aliased | 57.2 / 57.4 | 46.3 / 46.6 | 80.5 / 78.5 | 0.237 / 0.211 | 1.399 / 1.344 |

Held-out training records (never trained on), accuracy against hard gold, with the teachers' numbers on the whole
source for scale:

| Source | Questions | Head acc | Head ECE | Agrees with teacher | Clef-flash acc (all) | Clef acc (all) |
|---|---|---|---|---|---|---|
| procedural | 1,721 | 75.2 | 0.066 | 73.9 | 69.1 | 76.7 |
| n4ze3m | 329 | 87.2 | 0.098 | 84.2 | 87.5 | – |
| helmo | 36 | 86.1 | 0.161 | 88.9 | 89.8 | – |
| CLINC150 | 158 | 91.8 | 0.080 | 91.8 | 99.3 | – |
| Banking77 | 97 | 81.4 | 0.110 | 82.5 | 95.5 | – |

## Reading

- **The head alone does not reach the pass mark** (within 3 points of the teacher, ECE within 0.02). The gaps are 6–9
  points on AG News, 16–20 on Banking77, 12–14 on CLINC150, and 2–6 on Emotion, where the teacher itself is weak.
  Calibration gaps are 0.03–0.07 ECE on the first three tasks.
- **The head learns the synthetic task families as well as the teachers do.** On held-out procedural questions it
  matches Clef (75 vs 77) and beats Clef-flash (69); on the synthetic n4ze3m records it matches Clef-flash (87 vs 88).
  These tasks have a fixed structure, and the frozen features carry enough for the head to find the answer.
- **It cannot separate many close, real-world options.** Banking77 and CLINC150 have 77 and 151 near-synonymous
  intents, and even on held-out records from the same training distribution the head gets 81% and 92% against the
  teachers' 96% and 99%. So this gap comes from what the frozen last layer exposes, not from unfamiliar data. This is
  what the adapter has to add.
- **Option order and naming still matter.** The aliased copies lose 4.4 points on Banking77 and 2.2 on AG News; the
  teachers lose under 1. The consistency loss between canonical and aliased copies, adopted for phase 3, targets this.
- **Calibration is already reasonable for a first pass** (ECE 0.06–0.11, down from 0.2 early in training) and has not
  been tuned: temperature fitting on the held-out slice is still to do.
- **Emotion** matches the teacher's level of difficulty (55 vs 57 accuracy), and is overconfident like the teacher.
  Do not use it as a calibration target.

## Next

Phase 3: LoRA on Qwen4's last layers together with the head, starting from this head, with the consistency loss added.
The plan's comparison of ranks 64 and 256 stands. A short pilot (about 30 minutes each, 1/10 of an epoch) would pick the
rank before the full run.
