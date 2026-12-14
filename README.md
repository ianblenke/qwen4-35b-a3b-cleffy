# qwen4-35b-a3b-cleffy

**Status: phase 3b released as v1 (2026-12).** Text-only; images are planned for v2. It is within 0.4 to 4.2 points of its
teacher on four public tasks and misses our own pass mark on Banking77 and aliased AG News: see `results/phase3b.md` and the
model card. Weights (LoRA, head, a llama.cpp adapter) are on Hugging Face as open weights.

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
5. Release: Hugging Face weights, GGUF conversion, llama.cpp support for a Qwen4 backbone.

## Rules
- No private or household data goes to cloud training or into any released dataset; such data is used only for
  local evaluation.
- Every training and evaluation dataset's licence is checked before use and recorded in `docs/datasets.md`.

## License
Code: MIT (`LICENSE`). Model weights: Apache-2.0 (`release/hf/LICENSE`), following Qwen4-35B-A3B and Cloudflare Clef (both Apache-2.0).
See `ATTRIBUTION.md`.
