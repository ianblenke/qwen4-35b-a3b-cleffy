# Datasets and licences

Checked on Hugging Face on 2026-12-09 (dataset cards). "Eval" = scored only; "Train" = may be used for training data;
"Publish items" = per-item text may appear in released results files.

| Dataset | HF id | Licence (card) | Eval | Train | Publish items | Note |
|---|---|---|---|---|---|---|
| AG News | fancyzhx/ag_news | unknown (original corpus offered for research use) | yes | no | no | aggregate scores only |
| Banking77 | PolyAI/banking77 | CC BY 4.0 | yes (test split) | train split only | yes, with attribution | |
| CLINC150 (+OOS) | clinc/clinc_oos (`plus`) | CC BY 3.0 | yes (test split) | train split only | yes, with attribution | |
| Emotion | dair-ai/emotion (`split`) | other ("educational and research purposes") | yes | no | no | aggregate scores only |

Training data candidates, cards read 2026-12-10 (not yet downloaded):

| Dataset | Licence (card) | Rows | Label source | Use | Note |
|---|---|---|---|---|---|
| tasksource/procedural-typed-decisions | Apache-2.0; cite tasksource + Reasoning Core | 18 tasks x 20k/1k/1k | rule-computed, exact | train (sample); test split held out | choice options mostly lack descriptions |
| n4ze3m/typed-decisions-synth | MIT | 6,682 / 732 cases | DeepSeek V4.1 Flash (MIT), unreviewed | train | correct option often listed first: shuffle; its soft labels overconfident |
| helmo/synthetic-typed-decisions | MIT | 9,879 | DeepSeek-V4-Flash-0731 (MIT), schema-checked only | train, low weight | single question per record; score gold is mean/variance |
| m-lagnajit/calibrated-typed-decisions | CC BY 4.0 (+ per-source licences) | 21.6k | human gold + Qwen2.5-7B soft labels | not used | built from Banking77/CLINC150: may contain our test items |
| LocalLLaMA/typed-decisions | Apache-2.0 | 4 x 300/100 | unnamed ~4B teacher | held-out evaluation only | never train on it |
