# Teacher labels for the phase-1 training set (2026-12-11)

One G4 run labelled the phase-1 training set (`scripts/build_train.py` output, 127,041 records, sha256 04682f62…) with
both teachers, then rescored the fixed CLINC150 evaluation set (eval-v2).

| Step | Records | G4 time | Speed |
|---|---|---|---|
| Clef-flash, every record | 127,041 | 186 min | about 15,800 tokens/s |
| Select records for Clef (`select_second_teacher.py`) | 20,000 picked | – | – |
| Clef, selected records only | 20,000 | 79 min | about 4,900 tokens/s |
| eval-v2 CLINC150 rescore, both teachers | 1,000 per teacher | 16 min | – |

Selection: 348 records whose gold or Clef-flash answer is out-of-scope, plus a random sample of the 47,764 records with
at least one question where Clef-flash's top probability is below 0.6, capped at 20,000.

Outputs (not in git):

| File | Lines | sha256 |
|---|---|---|
| `clef-flash.jsonl` | 127,041 | 6642aee6… |
| `clef.jsonl` | 20,000 | 77c24f61… |
| `clef-ids.txt` | 20,000 | 44b43ce9… |

Every probability vector sums to 1, ids are unique, and `clef.jsonl` covers exactly the selected ids.

## CLINC150 with the fixed out-of-scope option (eval-v2)

eval-v2 changes only CLINC150: the out-of-scope option now reads "out of scope: none of the listed intents applies", and
the instruction tells the model to choose it when nothing fits. The other three tasks are byte-identical to eval-v1.

| Teacher | Variant | Accuracy | Macro-F1 | ECE | Brier | oos recall (75 items) | In-scope accuracy |
|---|---|---|---|---|---|---|---|
| clef-flash | canonical | 98.2 | 98.7 | 0.040 | 0.028 | 92.0 | 99.3 |
| | aliased | 98.0 | 98.6 | 0.057 | 0.029 | 90.7 | 99.3 |
| clef | canonical | 97.4 | 96.9 | 0.045 | 0.045 | 92.0 | 98.4 |
| | aliased | 97.6 | 97.0 | 0.059 | 0.040 | 92.0 | 98.6 |

No in-scope item was predicted out-of-scope by either teacher.

The baseline gap in out-of-scope recall (Clef-flash 82.7 vs Clef 92.0) came from the bare "oos" description. With a
readable description Clef-flash matches Clef, and Clef-flash is now slightly ahead on CLINC150 overall. Phase 0's
conclusion stands: Clef-flash is as good a teacher as Clef on the classification tasks.

## Teacher accuracy against rule gold

Top-1 agreement with gold, counting only questions whose gold is one-hot.

All records, Clef-flash:

| Source | Questions | Clef-flash |
|---|---|---|
| banking77 | 13,276 | 95.5 |
| clinc150 | 20,367 | 99.3 |
| helmo | 4,502 | 89.8 |
| n4ze3m | 46,638 | 87.5 |
| procedural | 214,942 | 69.1 |

On the 20,000 selected (hard) records, Clef is clearly better on procedural reasoning:

| Source | Questions | Clef-flash | Clef |
|---|---|---|---|
| n4ze3m | 9,684 | 80.2 | 85.3 |
| procedural/event_state_reconstruction | 1,836 | 72.4 | 90.3 |
| procedural/instruction_execution | 4,097 | 64.7 | 84.9 |
| procedural/state_perturbation | 3,610 | 55.0 | 77.8 |
| procedural/needle_retrieval | 538 | 46.7 | 72.3 |
| procedural/taxonomy_routing | 3,209 | 49.2 | 66.6 |
| procedural/arithmetic | 6,366 | 58.7 | 66.5 |
| procedural/graph_navigation | 2,868 | 38.7 | 46.7 |
| procedural/policy_applicability | 2,484 | 52.9 | 52.3 |
| clinc150 | 376 | 89.9 | 90.4 |
| banking77 | 187 | 42.8 | 39.0 |

The two teachers agree on the top answer for 66% of these questions, and the mean total-variation distance between
their distributions is 0.26.

## What this means for training

- **Gold stays the main target on procedural records.** Clef-flash gets 69% of procedural questions right, so its
  distributions are useful for calibration on those records but should not outweigh the gold cross-entropy term.
- **Use Clef's labels where they exist.** On the hard records Clef beats Clef-flash by 5–25 points on most procedural
  tasks. The KL target for the 20,000 selected records should be Clef's distribution (or a mix weighted towards it), not
  Clef-flash's.
- **Relabelling more procedural records with Clef would help.** Clef ran at about 4,900 tokens/s here, so relabelling
  the other 53,956 procedural records would take roughly 3–4 G4 hours.
- **The selected banking77 records look mislabelled or ambiguous.** Both teachers agree with gold on only about 40% of
  them. Check a sample before trusting the gold on these records.

## Second Clef pass (2026-12-11)

Clef then labelled every procedural record it had not seen (53,956 records, 176 min at about 5,150 tokens/s, same
kept G4). `clef.jsonl` now covers 73,956 records (the first 20,000 plus all procedural), sha256 571ae26e…, and its ids
match `clef-ids-2.txt` exactly.

Accuracy against hard rule gold on all 214,942 procedural questions:

| Task | Questions | Clef-flash | Clef |
|---|---|---|---|
| all procedural | 214,942 | 69.1 | 76.7 |
| state_perturbation | 11,644 | 57.9 | 78.8 |
| event_triggered_execution | 11,752 | 50.0 | 62.4 |
| taxonomy_routing | 11,659 | 63.0 | 76.3 |
| record_aggregation | 15,199 | 64.0 | 75.3 |
| policy_under_uncertainty | 4,330 | 71.0 | 82.9 |
| instruction_execution | 19,216 | 78.8 | 89.2 |
| arithmetic | 17,007 | 60.2 | 67.5 |
| graph_navigation | 11,709 | 53.4 | 56.5 |
| policy_applicability | 11,592 | 58.7 | 56.7 |
| evidence_sufficiency | 5,748 | 74.6 | 73.9 |

Clef is the better teacher on 16 of the 18 procedural tasks, so every procedural record now trains against Clef's
distribution. Even so, Clef misses about a quarter of procedural questions, so the gold cross-entropy term stays.
