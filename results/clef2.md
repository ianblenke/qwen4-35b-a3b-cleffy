# Cloudflare Clef-2 against Cleffy (2026-12-15)

Clef-2 (`Cloudflare/clef-2`, Apache-2.0, revision 0fe0dd34) scored on exactly the sets used for Cleffy v1/v2 and the earlier teachers:
`eval-v2` text (500 items per task, canonical and aliased), the unseen set (LocalLLaMA 2,000 scored questions, procedural 6,481),
and the v2 image sets regenerated from the same seeds (300 items of ui and visual, 250 of each rendered set; `scripts/teacher_eval*.py`,
`scripts/label.py`, `scripts/colab/clef2/`). One Colab G4 session, bf16, about 8 compute units. Aggregates only: `results/clef2/*.json`.

## What Clef-2 is

Same architecture as Qwen4-35B-A3B (config identical) with a vision tower, a Clef joint head of the same design (4 layers, width 1024), and
Cloudflare's own encoder/loader. Its backbone is a **full fine-tune**, not a merged LoRA: sampled routed-expert tensors differ from the base
by about 3% (relative norm) in every layer tested, attention, linear-attention and shared-expert projections differ too, and embeddings, the
vision tower and part of the routers match base. The delta of an attention or shared-expert projection is low rank (99.9% of its energy
in rank 256), but the expert deltas were not analysed and are not a LoRA. So it cannot ride on a shared chat backbone the way Cleffy does.
(Sampling method: remote 2 to 8 MB reads of tensors against `Qwen/Qwen4-35B-A3B`; not every tensor was compared.)

## Text (accuracy %, canonical / aliased, no temperature)

| Task | Clef-2 | Cleffy v2 | Cleffy v1 | Clef-flash | Clef |
|---|---|---|---|---|---|
| AG News | **89.0 / 89.8** | 86.0 / 84.8 | 85.8 / 85.0 | 88.2 / 88.2 | 88.6 / 89.2 |
| Banking77 | **97.2 / 97.0** | 93.8 / 92.4 | 93.2 / 92.4 | 96.8 / 96.6 | 95.0 / 94.8 |
| CLINC150 + OOS | **98.8 / 99.0** | 95.2 / 94.8 | 96.2 / 94.6 | 96.6 / 95.8 | 97.4 / 97.2 |
| Emotion | 57.2 / 59.0 | 54.8 / 55.8 | 54.8 / 55.8 | 57.2 / 57.4 | 57.4 / 57.8 |

ECE (canonical): Clef-2 AG News 0.045, Banking77 0.009, CLINC150 0.007, Emotion 0.263; Cleffy v2 0.062, 0.044, 0.051, 0.215.
Clef-2 is the best of all five on every task except Emotion (equal to the teachers there, subjective labels). Against Cleffy v2 it is higher on
all 8 task-and-variant cells, by 2.4 to 4.6 points. At n = 500 one accuracy has a standard error of about 1.6 points and the two models'
items are not paired in the saved files, so no single cell is significant; the consistent direction across eight cells is the evidence.

| Unseen | Clef-2 acc / ECE | Cleffy v2 | Clef-flash | Clef |
|---|---|---|---|---|
| LocalLLaMA typed decisions (2,000) | 72.9 / 0.030 | 72.7 / 0.037 | 70.4 / 0.018 | 72.1 / 0.024 |
| Procedural (6,481) | 81.8 / 0.075 | 91.2 / 0.106 | 69.9 / 0.057 | 76.9 / 0.039 |

LocalLLaMA (a different teacher's labels, the fairest comparison for real-world decision records) is a tie. Procedural is not comparable:
Cleffy trained on rule-computed gold labels from those families. Clef-2 is 5 points above Clef (76.9) and 12 above Clef-flash (69.9) there.

## Images (accuracy % / ECE)

| Set | Clef-2 | Cleffy v2 | Clef-flash | Clef |
|---|---|---|---|---|
| ui (synthetic screens) | 99.0 / 0.022 | **100.0** / 0.040 | 99.0 / 0.050 | 100.0 / 0.053 |
| visual (shapes) | 83.0 / 0.081 | **87.7** / 0.042 | 79.3 / 0.044 | 82.7 / 0.052 |
| Banking77 as a picture | **96.4** / 0.029 | 94.0 / 0.049 | 96.4 / 0.045 | 95.6 / 0.046 |
| CLINC150 as a picture | **98.4** / 0.022 | 94.4 / 0.061 | 98.0 / 0.052 | 96.8 / 0.054 |
| AG News as a picture | 86.8 / 0.066 | 85.2 / 0.060 | 89.2 / 0.030 | **90.0** / 0.041 |
| Emotion as a picture | 57.6 / 0.235 | 50.0 / 0.247 | 57.6 / 0.234 | 56.8 / 0.211 |

Same synthetic-data caveat as v2: Cleffy trained on this kind of picture (ui, shapes), the teachers and Clef-2 did not, so Cleffy's ui and
shapes wins are in-distribution. On the rendered public sets, Clef-2 is 2.4 to 7.6 points above Cleffy v2 (AG News 1.6).

## Throughput (not latency)

Batch 8, bf16, one G4 (96 GB), n-gram table on the CPU, includes encoding: AG News 1,000 items 65 s, Banking77 218 s, CLINC150 414 s, Emotion 34 s
(the cost follows the size of the option list in the prompt). Single-request latency in the target deployment was not measured: Clef-2 was never served there.

## Fit for a single-GPU deployment (analysis, not measured)

- Cleffy runs on the chat backbone already in VRAM through a 460 MB runtime LoRA; the head runs on the CPU. Zero extra GPU memory.
- Clef-2 needs its own 35B backbone. Quantised to 4-bit that is about 19 GB, against 23 GB of GPU of which `llama-qwen4` holds 21.7 GB. It does not fit beside the chat model. Replacing the chat model with it is not an option (it is a decision model, not a chat model).
- Hosting Clef-2 elsewhere (the Spark has 128 GB unified memory) puts a network hop and another host in the path of the agent's gates (tool pick, injection scan, claim-check).
- The headline gain is on public classification tasks. The target deployment's own uses (tool pick, injection scan, claim-check) are different records and the only fair test is a deployment-shaped eval from shadow-mode logs, which are private and would have to be scored locally.

## Verdict

Clef-2 is the better decision model on every public text task, better calibrated, and as good as or better on rendered text; Cleffy v2 wins only on its own synthetic image families. On quality alone, Clef-2. For serving on a single 24 GB GPU, only Cleffy fits. The practical path is to **use Clef-2 as the teacher for the next Cleffy** (Apache-2.0, labels from the stronger model, and Cleffy keeps the shared backbone), and to decide whether to host Clef-2 separately only after a deployment-shaped eval shows the gap matters for the deployment's own decisions.
