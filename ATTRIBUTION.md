# Attribution
- Qwen4-35B-A3B (Qwen Team): base model, Apache-2.0 (model card checked 2026-12-13).
- Cloudflare Clef and Clef-flash (Cloudflare/clef, Cloudflare/clef-flash, Apache-2.0, licence field checked 2026-12-13):
  design reference and distillation teachers. `cleffy/joint_schema_model.py` is Cloudflare's file, unchanged (see
  `cleffy/NOTICE`); the Apache-2.0 text is in `release/hf/LICENSE`.
- Banking77 (PolyAI; Casanueva et al., 2020), CC BY 4.0: training split used for training, test split for evaluation.
- CLINC150 / clinc_oos `plus` (Larson et al., 2019), CC BY 3.0: training split used for training, test split for
  evaluation.
- tasksource/procedural-typed-decisions (Apache-2.0; cite tasksource and Reasoning Core): 60k records sampled from its
  train split for training; its test split for evaluation.
- n4ze3m/typed-decisions-synth (MIT): training. Its own soft labels were dropped and replaced by the teachers'.
- helmo/synthetic-typed-decisions (MIT): training at half weight.
- LocalLLaMA/typed-decisions (Apache-2.0): held-out evaluation only, never trained on.
- tasksource/tasksource-jev-typed-decisions (mixed source terms; cite tasksource): v4 training on 341 of its sources, and 40 others as a test. Every
  source with its licence tag is listed in `docs/v4-sources.tsv`; the tags are the collection's own best effort, see `docs/datasets.md`.
- Team-ACE/ToolACE (Apache-2.0): v4 training (tool questions). NousResearch/hermes-function-calling-v1 (Apache-2.0): list test only.
- Decision Index kit (github.com/apolinario/decision-index): used for scoring; its suite is not redistributed.
- Cloudflare Clef-2 (Cloudflare/clef-2, Apache-2.0): teacher for v3 and for the replayed records in v4.
- AG News (fancyzhx/ag_news, licence unknown on the card; original corpus offered for research use) and Emotion
  (dair-ai/emotion, "other": educational and research purposes): evaluation only, aggregate scores only. No item text from
  either is published.
- Not used: m-lagnajit/calibrated-typed-decisions (built from Banking77/CLINC150, may contain our test items).
- llama.cpp (MIT): `scripts/serve` use its converter and server; no llama.cpp code is redistributed.
- Unsloth's Qwen4-35B-A3B UD-IQ4_XS GGUF: used for the serving check only; none of its files are included.
Licences are recorded in `docs/datasets.md` (checked 2026-12-09; the licence fields were re-read 2026-12-13 and had not changed).
