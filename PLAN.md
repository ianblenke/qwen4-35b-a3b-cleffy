# Plan: cleffy, our own Clef-style decision model on Qwen4-35B-A3B

Written 2026-12-05, project started 2026-12-09. Status (v2 started 2026-12-14, see "v2 plan" below): phase 0 done 2026-12-10; phase 1 labelling done 2026-12-11 (results/teacher-labels.md); phase 2 done 2026-12-11 (results/phase2-head.md: head alone is 6-20 points short, adapter needed); phase 3 next. Follows the Ultravox adapter run (published 2026-12-09).
Estimates are unmeasured guesses unless marked "measured".

## Can it be done?

We can build our own; we cannot reproduce Cloudflare's training.

Released by Cloudflare (Apache-2.0): merged weights, the joint head, inference and encoding code.
Not found: training code, training data (including synthetic data), hyperparameters, teacher models.
Published description only: label-smoothed cross-entropy plus a Brier loss, synthetic data permuting field
order, prompts and schema structure, and a reinforcement step for calibration (RLCD).

Evidence it carries across bases: Cloudflare ships Clef on Qwen3.8-27B, clef-flash on Qwen3.5-9B and
clef-omni on a mixture-of-experts Qwen3 model. No Qwen4 version found.

## What Cloudflare changed (read from our local clef-lora-f16.gguf; community-extracted adapter)

- LoRA on layers 40-63 of 64 (last 24), ranks mostly about 256 (up to 320), 668M parameters.
- Attention, linear-attention (state-space) and feed-forward weights all changed.
- Head: width 1024, 2 evidence-routing layers + 4 decoder layers; input size = backbone hidden size.

## Differences on Qwen4

| | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|
| Layers / hidden | 64 / 5120 | 40 / 2048 |
| Feed-forward | dense | 256 experts + 1 shared |
| Head | released | must be trained from scratch (2048 input) |

- Analogous adapter range: the last 15 layers (25-39).
- Expert weights are packed 3-D tensors that standard LoRA tooling does not wrap. v1: attention,
  linear-attention and shared-expert weights only; add expert LoRA only if v1 falls short.
- llama.cpp mainline already has /v1/systemone and Clef support (Qwen3.5-family and Qwen3 Omni MoE
  backbones, via a head mixin). A Qwen4 backbone needs a small new architecture plus a converter class.

## Approach: distil from Cloudflare's Clef

Teacher: Cloudflare/clef (its probabilities per option). Student: Qwen4 + LoRA + new head.
Loss: KL to the teacher, label-smoothed cross-entropy where a true label exists, Brier.
Teacher and student do not fit one 96 GB GPU together (about 54 + 70 GB), so label first, train second.

## Phases and gates

0. Evaluation set and teacher baseline (about 1 day, free or nearly). Public tasks, at least 500 items each
   (AG News, Banking77, CLINC150, Emotion), accuracy and calibration error, plus shuffled option/field order.
   Check dataset licences (Banking77 CC BY 4.0, CLINC150 CC BY 3.0 reported; AG News and Emotion unchecked).
1. Training data: about 200k schema records from public text and synthetic schemas, labelled by the teacher.
2. Gate: train the head only on frozen Qwen4 features. Cheap; shows what the adapter must add.
3. LoRA + head. Compare ranks 64 and 256 on a small run, then the full run.
4. Evaluate against the teacher. Proposed pass mark: within 3 points accuracy on each task and
   calibration error no worse than 0.02 above the teacher.
5. Release on GitHub and Hugging Face; GGUF conversion and a llama.cpp patch.

## Phase 1 plan: training data (draft 2026-12-10, not yet approved)

Teacher choice (from the phase-0 baseline, results/teacher-baseline.md): Clef-flash labels everything; Clef relabels
only the records where Clef-flash is unsure (top probability under 0.6) or picks a "none of these" option. Emotion-style
subjective labels are not used as soft targets.

Sources (cards read 2026-12-10; details in docs/datasets.md):

| Source | Records used | Labels kept | Teacher pass |
|---|---|---|---|
| tasksource/procedural-typed-decisions (Apache-2.0, rule labels) | 60k of 360k train, stratified over the 18 tasks | exact rule labels | Clef-flash soft labels |
| n4ze3m/typed-decisions-synth (MIT) | all 6.7k train cases (23k questions) | its gold; drop its own soft labels (overconfident) | Clef-flash |
| helmo/synthetic-typed-decisions (MIT) | all 9.9k, at low weight | its gold | Clef-flash |
| Banking77 train (CC BY 4.0) | all 10k | human gold | Clef-flash |
| CLINC150 `plus` train (CC BY 3.0) | all 15k | human gold | Clef-flash, oos items also Clef |
| Augmented copies of the above | about 60k | same as the source | same as the source |

Augmentation (as Cloudflare describes): shuffle option order, rename options to neutral ids with the name in the
description, shuffle field order, and merge 2-4 single questions about one text into one multi-question record.
Total about 160k records.

Not used: m-lagnajit/calibrated-typed-decisions (built from Banking77/CLINC150, and its source splits are not stated,
so it may contain our test items); AG News and Emotion (licence); LocalLLaMA/typed-decisions (held-out test).

Held-out evaluation, never trained on: AG News, Emotion, LocalLLaMA/typed-decisions test (400 cases, a different
teacher's labels, so it measures transfer, not agreement), and the procedural test split. Banking77/CLINC150 test
splits remain but count as in-distribution.

Cost, from the measured phase-0 speed (Clef-flash 9.4 records/s, Clef 3.8 records/s at batch 8 on one G4): Clef-flash
on 160k is about 4.7 h, Clef on about 20k is about 1.5 h, so roughly 80 units, perhaps 50 if a larger batch speeds it
up. The rescore of CLINC150 with the fixed "none of these" description rides along (about 3 units). Spend only after
approval; one session per teacher, results copied home as they go.

## Lessons from open Jev alternatives (researched 2026-12-10, public pages; numbers self-reported unless noted)

Projects read: Kev 9B (Apache-2.0; LoRA + pointer head on Qwen3.5-9B, the closest design to Clef), Laya (Apache-2.0;
ModernBERT + head, describes an RLCD-style RL step), Nimble (Bespoke Labs; minimal-pair data, licence not stated),
SemIf/OpenJev (MIT; frozen-model logit readout + temperature), NanoJev (games only), decider-2b (some non-commercial
training data: do not distil from it), jevmark/CAPS (Apache-2.0; calibration study). Rizzo could not be verified.
Jev itself is TypeSafe's closed hosted model.

Adopted for phases 2-4 (no extra labelling cost):
1. Consistency loss between each record and its aliased copy (Kev's `--perm_kl`: order and naming of options should
   not change the answer). Our aliased copies already pair up.
2. Ranked probability score for score-type questions alongside the Brier term (partial credit for adjacent levels,
   as Cloudflare's blog describes for its RL step).
3. Calibrate after training with one temperature per question type, fitted on a held-out slice of the training
   records, never on training data (Laya's miscalibration came from fitting on training data; a single temperature
   beat finer tables and isotonic regression in a third-party reproduction, arXiv 2609.33843).
4. Evaluation additions: the public Decision Index harness (github.com/apolinario/decision-index, MIT code; rebuild
   the 0.2.1 edition locally, eval only, never train on it; no score-type questions), Kev's frozen out-of-domain suites
   (check per-source licences), a contrast-group metric (both members of a minimal pair right), and per-type ECE and
   Brier against a base-rate baseline.

Deferred: an RL calibration step (in jevmark's study REINFORCE with a Brier/log reward collapsed ordinal accuracy and
cross-entropy + temperature was not beaten; revisit only if calibration misses the pass mark); contrastive
minimal-pair data generation (Nimble) and distractor-option insertion (Kev), both need new teacher labels;
DecisionBank / OpenDecisions (licence not found).

Teacher note: Cloudflare's card gives Clef-flash 66.8 macro-F1 on CLINC150+OOS and 35.6 on RAGTruth (Clef 97.4 / 79.4).
Our own phase-0 run measured Clef-flash at 97.6 on CLINC150, so the card's number is not reproduced; out-of-scope
records go to Clef anyway, and hallucination-detection data, if added later, should be labelled by Clef.

## Cost (guess)

Teacher labelling 30-50 units; head baseline under 20; adapter runs 100-300. Total about 150-400 Colab units.
Calendar: about 3-6 days including porting. Reference (measured): the Ultravox run does about 1 step/s at
batch 8 on one G4, 12.35 units/hour.

## Risks

- Without Cloudflare's data variety the student may match benchmarks and miss on unusual schemas.
- A distilled student inherits teacher mistakes (our earlier Clef test found Emotion overconfident).
- Qwen4's 2048 hidden size gives the head less to read than 5120.
- Qwen4 control tokens are assumed to encode like Qwen3.8's; verify against Cloudflare's encoder.

## Rules

Private data (our own decision logs, images) stays local: never to Colab, never in a released dataset.
Use it only for a local evaluation.

## Decisions (user, 2026-12-05)

Name: cleffy (our own take on Clef, not an official Clef training). Text only first; images immediately after.

## Open questions

1. (Resolved 2026-12-09: repository name qwen4-35b-a3b-cleffy.)

## v2: images (immediately after v1)

Qwen4 has its own vision tower and llama.cpp converts it. Keep the v1 code multimodal-ready: the head reads
hidden states at every position, image positions use token id 248056 for the n-gram lookup (as in the Ultravox work),
and training data keeps an optional image field. v2 adds image decision data and a teacher pass with images.

### v2 plan (2026-12-14; user approved Colab spend and an unattended run). RESULT: results/v2.md (trained, scored, PUBLISHED 2026-12-15 in the HF repo under v2/)

Findings before starting (free, read-only): both teachers we hold (Clef 27B, Clef-flash 9B) are `Qwen3_5ForConditionalGeneration`
with a vision tower and processor, so they can label image records; Cloudflare publishes no image evaluation and its training data
is synthetic and unreleased. Public image-decision data is mostly unusable for an Apache-2.0 release (ScienceQA non-commercial and
share-alike, Mind2Web OPEN-RAIL, GUIrilla non-commercial; not all licences checked), so v2 trains on data we generate ourselves.

Data (`scripts/build_v2.py`, pure PIL, deterministic, generated on the runtime): (txt) a v1 training record whose state is rendered
as a picture, with the same gold and teacher targets (about 14k); (ui) synthetic screens (forms, login, error pages, dashboards,
dialogs, loading and empty states) with exact gold: did the action succeed, which kind of screen, how broken (about 14k); (vis)
procedural shapes: dominant colour/shape, count, presence, position of the largest (about 7k). Replay: about 16k v1 text records
(whole canonical/aliased groups, `scripts/mix_v2.py`) so the text path does not drift. Evaluation (`eval-v2img`): ui and visual
held-out sets, plus the four v1 tasks rendered as images, next to the unchanged text eval-v2.

Training: continue from the phase-3b head and adapter (rank 256 on layers 25-39), vision tower frozen, 1 epoch, same loss. The trainer
now routes records with images through the full model (`cleffy/model.py`: placeholders from the processor's grid, pixel values loaded
per batch; image tokens 248056, start 248053, end 248054; mm_token_type_ids for 3D positions). Teacher reference: Clef-flash and Clef
scored on the same image eval sets (`scripts/teacher_eval_img.py`). Launcher: `scripts/colab/v2/launch_v2.sh` (session cleffy5, a G4;
smoke test first, then the full run; the checkpoint is copied home every 2 hours).

Gates: text regression on eval-v2 no worse than 1 point against phase 3b; image tasks within 3 points of the teachers (or above
them where gold is exact); calibration error within 0.02 on the image sets after a per-family temperature fit. Not covered by v2:
real screenshots and photos (our data is synthetic; a small hand-labelled real set is the next check), video, any private data.

Free probe (CPU host, 2026-12-14, `scripts/v2_image_probe.py`, aggregates only; AG News items are not published): Clef-flash scored
60 AG News items as text and as a rendered picture of the same text with an empty text state: accuracy 88.3% both ways, same answer on
96.7%, mean confidence 85.0% vs 85.7%, mean probability of the gold label 79.2% vs 79.1%, about 100 extra tokens per image. So the
teacher reads rendered text through its vision tower as well as it reads text, which supports using text-state labels for the
rendered-text family. Two Banking77 items also matched (too slow on CPU for more).

### v2 use case: judging a recording of someone using a web app (asked 2026-12-11; not tested)

Treat the recording as a short sequence of keyframes (one per action or large screen change), not as full video, and pair
them with the action log and, where available, the page text or accessibility tree as the record's state. Typical
questions: did the step succeed (yes/no), which error is shown (choice), how broken the page looks (score). It rides on the
v2 image path (same vision tower and head); no separate video path is planned. Open points: Qwen4's reading of small
screenshot text is untested; we have no screenshot decision data or teacher for it (whether Clef accepts images is
unchecked); calibration over a long sequence of screens is unmeasured. Recordings of real accounts or household data stay
local (evaluation only, never Colab or a released dataset); training needs synthetic or public pages. A cheap first step
after phase 3: a few dozen recordings of a test web app with hand-marked answers, scored with the existing Clef models on
keyframes. True video (Qwen4 has video tokens and Clef's code has a video placeholder) would be a later v3.

## Adapting the expert layers (researched 2026-12-05, from fetched pages; not tested by us)

- PEFT `target_parameters` can put LoRA on the packed 3-D expert weights. It rebuilds the whole expert stack's
  delta on every forward (peft issue 4230), so it is slow; merge before inference.
- Axolotl advertises ScatterMoE LoRA on MoE experts; Qwen4 not named. ms-swift added Qwen4-35B-A3B on 2026-12-04;
  expert flags not checked. Unsloth's Qwen4 guide does not say.
- llama.cpp expert-LoRA support is unconfirmed. Merging into the weights avoids it, but then the adapter cannot be
  switched per request on shared chat weights.
- Plan: train without experts first, then an ablation with small-rank per-expert LoRA via PEFT; move to a
  ScatterMoE-style kernel only if experts help and speed hurts.

## Teachers and data beyond Clef (researched 2026-12-05, cards and listings only)

Teachers: Cloudflare/clef (primary), Cloudflare/clef-flash, vllm-sr/Decision-2.0-Lux-9B (all Apache-2.0, per-option
probabilities; no output-training restriction seen in the cards). Others to read: t-tech/T-Decision,
Valen-Decision, internlm/Intern-Decision (Apache-2.0).
Where teachers disagree and there is no true label, drop or down-weight the record.

Data candidates: tasksource/procedural-typed-decisions (Apache-2.0, rule-computed labels),
n4ze3m/typed-decisions-synth (MIT), helmo/synthetic-typed-decisions (MIT; generator DeepSeek, check its terms),
m-lagnajit/calibrated-typed-decisions (CC-BY-4.0), plus public human-labelled classification sets.

Keep out of training: LocalLLaMA/typed-decisions and its translations (held-out evaluation), non-commercial or
"other" licensed sets, and anything labelled by Jev until its terms are read. Check each card before use.

## Sources

- https://huggingface.co/Cloudflare/clef (card, joint_schema_model.py, joint_head_config.json)
- https://blog.cloudflare.com/clef-decision-models
- https://huggingface.co/trevest/Qwen3.8-27B-Clef-LoRA-GGUF
- llama.cpp master 489b744: src/models/clef*.cpp, conversion/clef.py, tools/server/server-decision.cpp
- our earlier Clef feasibility test (AG News / Emotion on a Qwen3.8-27B build; not published)
