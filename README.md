# qwen4-35b-a3b-cleffy

**Status (2026-12-27): v1 (text), v2 (images), v3 (Clef-2 labels) and v4 (broad known answers, read twice) are released** in the same Hugging Face repo as open weights:
https://huggingface.co/ianblenke/qwen4-35b-a3b-cleffy

- **v1 (repo root): text only.** Within 0.4 to 4.2 points of its teacher on four public tasks; misses our own pass mark on
  Banking77 and aliased AG News. See `results/phase3b.md` and the model card. Includes a llama.cpp adapter.
- **v2 (`v2/` folder): adds picture input.** A one-epoch continuation of v1 trained on synthetic images (rendered text, UI
  screens, shapes). Meets the pass mark on synthetic UI screens, shapes and Banking77 as a picture; misses it on CLINC150, AG News
  and Emotion as pictures; text accuracy did not regress. The image data is synthetic, so real screenshots and photos are
  untested, and there is no GGUF adapter for v2 (the llama.cpp image path is untested). See `results/v2.md`.
- **v3 (`v3/` folder): v2 continued on Clef-2 labels.** Level with v2 on accuracy (CLINC150 +1.4 to +1.6), better calibrated on
  unseen sets, worse calibrated on AG News and Emotion, and still 2 to 4 points behind Clef-2 on public text. No GGUF adapter.
  See `results/v3.md`.
- **v4 (`v4/` folder): v3 continued on known answers from 341 public task sources, and made to read each request twice.** On our sample of
  the Decision Index 49.6 -> 61.4, on task sources it never trained on 76.3% -> 84.9%, and it no longer says yes to every tool in a list.
  Too careful on "select all that apply" with several right answers, twice the input tokens, pictures not tested again (use v3 for those).
  Text training data has mixed licences, see `docs/v4-sources.tsv`. No GGUF adapter. See `results/v4.md`.

cleffy is our own Clef-style decision model on **Qwen4-35B-A3B**: given a record and a typed question (choice,
yes/no, number, ...), it returns calibrated probabilities over the answer options instead of free text. It follows
the design Cloudflare published for [Clef](https://huggingface.co/Cloudflare/clef) (a LoRA on the backbone plus a
small joint schema head reading its hidden states), distilled from Cloudflare's released Qwen3.8-27B Clef. It is not
an official Clef and is not affiliated with Cloudflare.

Why Qwen4-35B-A3B: about 3B active parameters per token, so decisions are cheap to serve next to chat on the same
weights.

## Plan
See [PLAN.md](PLAN.md). Phases, each with a gate before the next spend:

0. Evaluation set and teacher baseline (public tasks, accuracy and calibration, shuffled option and field order).
1. Training data: public and synthetic schema records, labelled with the teacher's probabilities.
2. Head only on frozen Qwen4 features (cheap gate).
3. LoRA + head; rank comparison, then the full run.
4. Evaluation against the teacher (pass mark in PLAN.md).
5. Release: Hugging Face weights, GGUF conversion, llama.cpp support for a Qwen4 backbone (v1 done).
6. v2: image input (done; see `results/v2.md`).

## Rules
- No private or household data goes to cloud training or into any released dataset; such data is used only for
  local evaluation.
- Every training and evaluation dataset's licence is checked before use and recorded in `docs/datasets.md`.

## License
Code: MIT (`LICENSE`). Model weights: Apache-2.0 (`release/hf/LICENSE`), following Qwen4-35B-A3B and Cloudflare Clef (both Apache-2.0).
See `ATTRIBUTION.md`.
