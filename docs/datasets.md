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

More candidates, cards and row counts read 2026-12-18 (nothing downloaded; licences are as stated on each card, and the cards
for LLM-generated sets do not say whether the generator's terms add limits). None is in our typed-decision schema: each needs a
conversion script and teacher relabelling (Clef-2 soft labels) before it can be a training record.

Injection and jailbreak detection (binary label; the first two are agentic or indirect, the shape of tool-output scanning):

| Dataset | Licence (card) | Rows | Use | Note |
|---|---|---|---|---|
| 3nesdeniz/agentic-prompt-injection-boundary-pairs | CC BY 4.0 | 1,200 | train (candidate) | paired attack and benign hard negatives; speaks to false positives |
| 3nesdeniz/agentic-prompt-injection-5k | CC BY 4.0 | 4,935 (2,750 injection / 2,185 benign) | train (candidate) | agentic and indirect; single curator, labels unreviewed by us |
| nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1 | CC BY 4.0 | 1,272 | train (candidate) | RL format (tool catalogues, injected tool outputs); needs flattening; nine enterprise domains |
| neuralchemy/Prompt-injection-dataset | Apache-2.0 | 22,193 | train (candidate) | injection plus jailbreak, card claims leakage-free splits; check overlap with the sets below |
| xTRam1/safe-guard-prompt-injection | none stated on the card | 10,296 | not used until licence is clarified | synthetic (GLAN-style) |
| deepset/prompt-injections | Apache-2.0 (card also lists CC BY 4.0) | 662 | held-out evaluation | small and old; cheap sanity check |
| jackhhao/jailbreak-classification | Apache-2.0 | 1,306 | held-out evaluation | jailbreak vs benign, not injection |
| Lakera/mosscap_prompt_injection | MIT | 278,945 | not used | every submitted prompt, not labelled as injection or not |

Tool use and intent (for tool-select, tool-pick, route):

| Dataset | Licence (card) | Rows | Use | Note |
|---|---|---|---|---|
| Team-ACE/ToolACE | Apache-2.0 | 11,300 | train (candidate) | dialogues with tool calls; an option set is built from the API pool |
| NousResearch/hermes-function-calling-v1 | Apache-2.0 | about 11.6k over five configs | train (candidate, low weight) | includes Glaive-derived and JSON-mode sets |
| Salesforce/xlam-function-calling-60k | CC BY 4.0, gated (auto) | 10K to 100K | train (candidate) | needs an HF login to download; check the gate terms |
| AmazonScience/massive | CC BY 4.0 | 100K to 1M, 51 languages | train (English subset, sample) | 60 intents; closest public set to route-style classification |

Open point: the household-shaped decisions (addressee, reply-length, paper-score, memory-worth) have no public set. The only
source is the deployment's own logs, which stay local and are never released.

## v4 training data (2026-12-27)

- `tasksource/tasksource-jev-typed-decisions` (card: "other", mixed source terms): 60,000 records from the 341 sources whose `license_use` field says "commercial", at most 278 each, plus 1,964 test records
  from 40 other sources. The card calls that field a best-effort classification, not legal clearance. We did not check each source. Tags and record counts: [`v4-sources.tsv`](v4-sources.tsv).
- About 15% of the 60,000 records carry share-alike tags (CC BY-SA) and about 3% GPL-family tags.
- Known wrong tag: `blog_authorship_corpus` (546 records) says Apache-2.0, but the dataset's own page (read 2026-12-27) allows non-commercial research use only. Leave it out of a next version.
- `Team-ACE/ToolACE` (Apache-2.0): tool questions. The same 341 sources also gave the checklist records (10,000 records together).
- Test only: `NousResearch/hermes-function-calling-v1` (Apache-2.0, includes the Glaive-derived sets) for the list test, and the Decision Index suite, which we rebuilt locally and do not redistribute.
