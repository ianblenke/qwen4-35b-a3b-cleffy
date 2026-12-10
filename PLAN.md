# Plan: cleffy, our own Clef-style decision model on Qwen4-35B-A3B

Written 2026-12-05, project started 2026-12-09. Status: phase 0. Follows the Ultravox adapter run (published 2026-12-09).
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
