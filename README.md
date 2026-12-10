# qwen4-35b-a3b-cleffy

**Status: in progress, nothing trained yet.** Weights will be published on Hugging Face as open weights when the
model passes its evaluation gate.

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
Code: MIT. Model weights (when released): Apache-2.0, following Qwen4-35B-A3B and Cloudflare Clef (both Apache-2.0).
See `ATTRIBUTION.md`.
