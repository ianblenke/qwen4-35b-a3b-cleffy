# Phase 0: teacher baseline

Both Cloudflare teachers, scored on the phase-0 evaluation set (`scripts/build_eval.py`): 500 test items per task, each in two
variants. **canonical** uses the dataset's label names as option ids. **aliased** renames the options to shuffled neutral ids,
so the label name appears only in the option description.

- Run: one Colab G4, 2026-12-10, `transformers` 5.26.0, bf16, batch 8.
- Teachers: `Cloudflare/clef-flash` @22b75507 and `Cloudflare/clef` @171287b2, each loaded with its own unmodified
  `joint_schema_model.py` (sha256 0e304cf7…, identical in both). Run with `USE_HUB_KERNELS=NO`, so no kernels were downloaded
  from the Hub.
- Script: `scripts/teacher_eval.py`.
- Compute: 6.7 units for this run, plus 1.4 units for a failed first attempt (hub-kernel fetch in offline mode).

Accuracy and macro-F1 are percentages. Macro-F1 is computed over label descriptions, because the aliased ids change per item.
Conf is mean top-1 probability. ECE uses 15 bins. NLL is the mean negative log-probability of the gold label.

| Task (options) | Teacher | Variant | Acc | Macro-F1 | Conf | ECE | NLL |
|---|---|---|---|---|---|---|---|
| AG News (4) | clef-flash | canonical | 88.2 | 88.5 | 88.5 | 0.037 | 0.352 |
| | | aliased | 88.2 | 88.5 | 87.2 | 0.040 | 0.369 |
| | clef | canonical | 88.6 | 88.8 | 91.0 | 0.030 | 0.363 |
| | | aliased | 89.2 | 89.4 | 89.2 | 0.021 | 0.347 |
| Banking77 (77) | clef-flash | canonical | 96.8 | 96.7 | 93.1 | 0.037 | 0.192 |
| | | aliased | 96.6 | 96.4 | 92.3 | 0.046 | 0.186 |
| | clef | canonical | 95.0 | 94.9 | 91.6 | 0.042 | 0.206 |
| | | aliased | 94.8 | 94.6 | 90.5 | 0.047 | 0.230 |
| CLINC150 + oos (151) | clef-flash | canonical | 96.6 | 97.6 | 89.6 | 0.070 | 0.234 |
| | | aliased | 95.8 | 97.4 | 88.4 | 0.074 | 0.244 |
| | clef | canonical | 97.4 | 96.8 | 92.7 | 0.051 | 0.165 |
| | | aliased | 97.2 | 96.8 | 89.9 | 0.082 | 0.188 |
| Emotion (6) | clef-flash | canonical | 57.2 | 46.3 | 80.5 | 0.237 | 1.399 |
| | | aliased | 57.4 | 46.6 | 78.5 | 0.211 | 1.344 |
| | clef | canonical | 57.4 | 45.8 | 79.0 | 0.216 | 1.350 |
| | | aliased | 57.8 | 46.2 | 76.9 | 0.197 | 1.280 |

CLINC150 split by out-of-scope, canonical variant (75 of the 500 items are oos):

| Teacher | oos recall | in-scope accuracy | in-scope items predicted oos |
|---|---|---|---|
| clef-flash | 82.7 | 99.1 | 1 |
| clef | 92.0 | 98.4 | 0 |

Time on the G4 for all 4,000 records: clef-flash 7 min, clef 20 min.

## Reading

- **Clef-flash is as good as Clef on these tasks.** It is within about 1.5 points everywhere and ahead on Banking77. The one
  real gap is out-of-scope detection on CLINC150, where Clef recalls 92% and Clef-flash 83%.
- **The models read the descriptions.** Aliased scores are within 1 point of canonical scores everywhere, so neither model
  relies on recognising the option ids.
- **Calibration is good except on Emotion.** Elsewhere ECE is 0.02–0.08. On Emotion both teachers are about 57% accurate
  but 77–80% confident. The dataset is known for noisy labels, which accounts for part of this. Emotion labels from either
  teacher should not be used as soft targets.
- **These results differ from Cloudflare's model card.** The card reports Banking77 macro-F1 94.2 (clef) and 90.9
  (clef-flash), and CLINC150+OOS macro-F1 97.4 and 66.8. Our Clef numbers are close to the card's, but our Clef-flash
  CLINC150 score is 30 points higher. Their suite (Decision Index 0.2.1) presumably differs in prompt, option wording or
  sampling, but we have not verified this. Cloudflare does not say whether Banking77 or CLINC150 were in its training data.
  The high in-scope accuracy (98–99%) is consistent with contamination, but does not prove it.

## Known issues in the evaluation set

- The CLINC150 out-of-scope option's description is just "oos". It is explained only in the question instruction
  ("Answer oos if none of the intents applies"), and in the aliased variant that instruction names an id the model never
  sees. A clearer description (for example "none of the listed intents") would make the oos result fairer. Fix in the next
  revision of `build_eval.py`. Rescoring CLINC150 with both teachers takes about 16 G4 minutes.
