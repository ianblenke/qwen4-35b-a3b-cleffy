---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
language: en
library_name: transformers
tags:
  - clef
  - decision-model
  - structured-output
  - classification
  - calibration
  - lora
  - gguf
datasets:
  - PolyAI/banking77
  - clinc/clinc_oos
  - tasksource/procedural-typed-decisions
  - n4ze3m/typed-decisions-synth
  - helmo/synthetic-typed-decisions
  - tasksource/tasksource-jev-typed-decisions
  - Team-ACE/ToolACE
---

# qwen4-35b-a3b-cleffy

A Clef-style decision model on `Qwen/Qwen4-35B-A3B`. Given a text record and a schema of typed questions (choice, score,
yes/no), it returns a probability for every allowed option of every question in one forward pass. There is no free-form
text generation and no output parsing.

It follows the design Cloudflare published for [Clef](https://huggingface.co/Cloudflare/clef): a LoRA on the backbone plus
a small joint schema head that reads the backbone's final hidden states. It was distilled from Cloudflare's released
Qwen3.8-27B Clef models (Clef-flash labelled every training record, Clef relabelled the uncertain ones). **It is not an
official Clef and is not affiliated with Cloudflare.** Code, evaluation scripts and the full results:
https://github.com/ianblenke/qwen4-35b-a3b-cleffy

Only the LoRA and the head are released; the Qwen4 backbone is not included. Text only: this version takes no images.

> ## v2 (images) is in the [`v2/`](v2/) folder
>
> Same schema and head design, adds picture input: a one-epoch continuation of the v1 weights on synthetic images (rendered
> text, UI screens, shapes). Everything below this box describes **v1 (text only)**, which is this top-level release and is
> unchanged. v2 has its own weights, PEFT adapter, code copy and card in `v2/`.
>
> | v2 on pictures (accuracy %) | v2 | Clef-flash | Clef |
> |---|---|---|---|
> | Synthetic UI screens | 100.0 | 99.0 | 100.0 |
> | Synthetic shapes | 87.7 | 79.3 | 82.7 |
> | Banking77 as a picture | 94.0 | 96.4 | 95.6 |
> | CLINC150 / AG News / Emotion as pictures | 94.4 / 85.2 / 50.0 | 98.0 / 89.2 / 57.6 | 96.8 / 90.0 / 56.8 |
>
> It meets our pass mark on UI screens, shapes and Banking77 and misses it on the other three rendered sets. Text accuracy did not
> regress against v1. The image data is synthetic: real screenshots and photos are untested, and there is no GGUF adapter for v2
> (the llama.cpp image path is untested). Details: `v2/README.md`.

> ## v3 (Clef-2 labels) is in the [`v3/`](v3/) folder
>
> v2 continued for one epoch with Clef-2 as the teacher. Level with v2 on accuracy (CLINC150 +1.4 to +1.6, within noise
> elsewhere), better calibrated on CLINC150, the picture sets, an unseen LocalLLaMA set and procedural records, worse
> calibrated on AG News and Emotion, and still 2 to 4 points behind Clef-2 on public text. No GGUF adapter. Details:
> `v3/README.md`.

> ## v4 (broad known answers, read twice) is in the [`v4/`](v4/) folder
>
> v3 continued for one epoch on known answers from 341 public task sources, tool questions and checklists; it reads each request twice.
> Our Decision Index sample 49.6 to 61.4, task sources never trained on 76.3% to 84.9%, lists of tools or checks fully right 50.6% to
> 77.3%; about level on the public text tasks. Too careful on "select all that apply" with several right answers, twice the input tokens,
> pictures not tested again (use v3 for those), and the training data has mixed licences. No GGUF adapter. Details: `v4/README.md`.

## Result in one paragraph

Against its teacher Clef-flash on four public tasks (500 items each), it is within 0.4 to 4.2 points of the teacher's
accuracy and within 0.02 of its calibration error. It **does not fully meet our own pass mark** (within 3 points and 0.02
ECE): it misses on Banking77 by 0.6 / 1.2 points and on the aliased AG News variant by 0.2. On a set of real-world
decision records produced by a different teacher it is level with the teachers. Details below.

## Files

| File | Purpose |
|---|---|
| `joint_head.safetensors`, `joint_head_config.json` | Joint schema head, 109M parameters, fp32 (Clef's head design resized to Qwen4's 2048 hidden size) |
| `lora.safetensors`, `lora_config.json` | LoRA, rank 256 / alpha 256, on layers 25 to 39, 115M parameters, fp32. Native format of the code in `cleffy/` |
| `peft/adapter_model.safetensors`, `peft/adapter_config.json` | The same tensors renamed to PEFT's key names (`base_model.model.` prefix, no `.default`), with `target_modules` limited to the trained layers. Verified tensor-for-tensor identical to `lora.safetensors`. **Loading through PEFT itself was not tested** (llama.cpp's LoRA converter accepted it) |
| `gguf/cleffy-lora-merged-f16.gguf` | The LoRA as a llama.cpp adapter, for GGUF backbones that store linear-attention weights fused as `attn_qkv_gate` (such as Unsloth's UD-IQ4_XS). See "llama.cpp" below |
| `temperatures.json` | Per-family temperatures and the fit results (see "Calibration") |
| `cleffy/` | Record encoding, batching, the model, loaders. `joint_schema_model.py` is Cloudflare's file, unchanged (see `cleffy/NOTICE`) |
| `LICENSE`, `SHA256SUMS` | Apache-2.0; checksums |

## Usage (transformers)

The backbone is `Qwen/Qwen4-35B-A3B` (bf16, about 70 GB; its n-gram embedding tables stay in host RAM, the rest fits on one
GPU). Needs a `transformers` version with `Qwen4MoeForConditionalGeneration`, `peft`, `safetensors`, `tiktoken`
and `trust_remote_code=True` for the tokenizer. This is the same code path the evaluation used (`scripts/train_head.py`).

```python
import sys, torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

path = snapshot_download("ianblenke/qwen4-35b-a3b-cleffy")
sys.path.insert(0, path)
from cleffy.model import (CleffyModel, add_lora, collate_records, encode_record,
                          load_backbone, load_head, load_lora)

base = snapshot_download("Qwen/Qwen4-35B-A3B")
tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
backbone = load_backbone(base, device="cuda")
add_lora(backbone, rank=256, alpha=256, first_layer=25)
load_lora(backbone, path)                       # reads lora.safetensors
model = CleffyModel(backbone, load_head(path, device="cuda")).eval()

record = {
    "state": "Our checkout started returning errors and orders are blocked.",
    "questions": {
        "department": {"type": "choice", "instructions": "Which team should handle the message?",
                       "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"}},
        "urgent": {"type": "noul", "instructions": "Does this message express urgency?"},
    },
}
enc = encode_record(tok, record)
batch = collate_records([enc], tok.pad_token_id, torch.device("cuda"))
with torch.inference_mode():
    logits = model(batch)[0]
for q, lg in zip(enc.questions, logits):
    print(q.question_id, dict(zip(q.option_ids, lg.float().softmax(-1).tolist())))
```

The prompt follows Qwen4's own chat format with thinking off (`Reasoning effort is set to off.`, then an empty
`<think></think>`); `encode_record` builds it. Record text is tokenized with special tokens split, so text such as
`<|im_end|>` inside a record cannot become a control token (Clef's encoder parses them).

## Calibration

Raw outputs are over-confident on some families and well calibrated on others. We fitted a temperature T per family on
held-out training records and apply `p ** (1/T)`, renormalised. Fitted values: procedural records 0.55, n4ze3m-style
synthetic records 0.50, Banking77 0.95, CLINC150 0.70. **One global temperature is harmful** (it makes AG News, Emotion
and the real-world set worse), so apply a temperature only to a task family you have re-fitted it on, and leave other
tasks at T = 1. `temperatures.json` holds the numbers; `scripts/fit_temperature.py` in the GitHub repo is the method.

## Results

500 test items per task, each scored twice: canonical, and aliased (option ids renamed to neutral ids with the name moved
into the description, fields shuffled). Accuracy in percent, canonical / aliased, no temperature applied. One accuracy has
a standard error of about 1.6 points at n = 500, so differences of a point or two are within noise.

| Task | cleffy (this model) | Clef-flash | Clef | ECE cleffy / Clef-flash |
|---|---|---|---|---|
| AG News | 85.8 / 85.0 | 88.2 / 88.2 | 88.6 / 89.2 | 0.055 / 0.037 |
| Banking77 | 93.2 / 92.4 | 96.8 / 96.6 | 95.0 / 94.8 | 0.049 / 0.037 |
| CLINC150 + out-of-scope | 96.2 / 94.6 | 96.6 / 95.8 | 97.4 / 97.2 | 0.048 / 0.070 |
| Emotion | 54.8 / 55.8 | 57.2 / 57.4 | 57.4 / 57.8 | 0.179 / 0.237 |

(CLINC150 uses an evaluation variant whose out-of-scope option reads "out of scope: none of the listed intents applies";
against the Clef-flash rescore on that variant, 98.2 / 98.0, the gap is 2.0 / 3.4. Emotion's labels are subjective and
every model is poorly calibrated on it.)

Unseen sets (not trained on):

| Set | n | cleffy acc / ECE | Clef-flash | Clef |
|---|---|---|---|---|
| LocalLLaMA typed-decisions (a different teacher's labels) | 2,000 | 72.9 / 0.039 | 70.4 / 0.018 | 72.1 / 0.024 |
| Procedural test split | 6,481 | 91.1 / 0.105 (0.012 with T = 0.55) | 69.9 / 0.057 | 76.9 / 0.039 |

Read the procedural row with care: this model trained on rule-computed gold labels from those task families and the
teachers did not, so it measures what the student learned from gold labels, not agreement with the teachers. The
LocalLLaMA row is the fair comparison.

After per-family temperatures, ECE (canonical / aliased): Banking77 0.032 / 0.042, CLINC150 0.025 / 0.040.

## Known limits

- **Does not meet the plan's accuracy bar on Banking77 and aliased AG News** (above). The gap to Clef-flash is 0.4 to 4.2
  points on the four tasks; the LoRA has had two passes of about 0.8 epoch each, and a third pass was judged likely to add
  little (the second pass lowered held-out loss from 0.728 to 0.691).
- **The released checkpoint is step 9,064 of a planned 9,452** of the second pass (95.9%): the training runtime was lost
  before the final weights could be fetched, so we scored and release the last saved checkpoint. The learning rate was
  already near its floor.
- **A student inherits its teacher's mistakes.** Labels come from Clef-flash (and Clef for hard records) plus gold labels
  where they exist. Emotion-style subjective labels were not used as soft targets.
- Text only, English-centred, single forward pass: it ranks options you give it. It cannot name an option you did not
  list. `encode_record` truncates the state to fit 16,384 tokens in total (a schema that alone exceeds that raises an error).
- Evaluated on four public classification tasks, one real-world set and a procedural set. Behaviour on other kinds of
  records is untested; calibrate on your own data before relying on the probabilities.

## llama.cpp (4-bit backbone)

`gguf/cleffy-lora-merged-f16.gguf` loads as a runtime adapter (`--lora`) on a Qwen4-35B-A3B GGUF. It exists because
Unsloth's `UD-IQ4_XS` GGUF stores the linear-attention `qkv` and `gate` weights as one fused tensor, while llama.cpp's
stock LoRA converter writes them separately; `scripts/serve/merge_lora_qkv_gate.py` (GitHub repo) rewrites the pairs
(rank 512, block-diagonal B). Tested only with that GGUF.

llama.cpp has no Qwen4 Clef architecture, so the head runs outside it (a sidecar): run the server with
`--embeddings --pooling none` to get the final hidden state of every token from `/embedding`, then run the head on those
vectors with `scripts/serve/sidecar_eval.py` as the reference. **Known issue:** on llama.cpp master at 261cd49,
`qwen4exp` reports `hc * n_embd` per token for embeddings while the tensor is `n_embd` wide, which aborts the server;
we tested with a local one-line patch (it disables the MTP head) and have not submitted it upstream.

Measured on 300 Banking77 items (150 canonical, 150 aliased): UD-IQ4_XS backbone plus this adapter and the head on CPU
scored 91.7%, against 93.7% for the bf16 transformers path on the same items (canonical 93.3 vs 94.0, aliased 90.0 vs
93.3). Six items were right in bf16 and wrong in the sidecar, none the other way; mean per-item maximum probability
difference 0.021. We did not separate the quantisation effect from other llama.cpp differences, and measured no other
task through this path.

## Training

- Backbone `Qwen/Qwen4-35B-A3B` @849378c8 (bf16), LoRA rank 256 / alpha 256 on layers 25 to 39 (attention, linear
  attention and shared-expert projections; routed experts untouched), trained together with the 109M head. The head
  started from a head trained on the frozen backbone.
- Data: 127,041 schema records built by `scripts/build_train.py` from the training splits of Banking77 (CC BY 4.0) and
  CLINC150 `plus` (CC BY 3.0), `tasksource/procedural-typed-decisions` (Apache-2.0, 60k of 360k, 18 task families),
  `n4ze3m/typed-decisions-synth` (MIT) and `helmo/synthetic-typed-decisions` (MIT, half weight), with aliased copies
  (shuffled option order, neutral option ids, shuffled fields). Soft labels: Clef-flash for every record, Clef for 20,000
  hard ones. AG News, Emotion and LocalLLaMA/typed-decisions were never trained on. No private data was used.
- Loss: label-smoothed cross-entropy to gold + KL to the teacher + 0.5 Brier + 0.5 ranked probability score (score
  questions) + 0.5 canonical/aliased consistency term.
- Run: first pass 9,208 steps of a planned 9,452 (0.8 epoch; stopped by its time limit), second pass from those weights
  with a new batch order, 9,064 steps of a planned 9,452 (peak learning rate 5e-5, decaying to 10% of peak). One Colab G4
  (about 2,500 tokens/s) per pass.

## License and attribution

Apache-2.0 (this release); see `LICENSE`. Base model: Qwen4-35B-A3B (Qwen Team, Apache-2.0). Design reference, record
encoding and head code: Cloudflare Clef (Apache-2.0, `joint_schema_model.py` unchanged). Teachers: Cloudflare/clef and
Cloudflare/clef-flash (Apache-2.0). Datasets with their licences: see the GitHub repo's `docs/datasets.md` and
`ATTRIBUTION.md`. Banking77 (PolyAI, Casanueva et al., 2020, CC BY 4.0) and CLINC150 (Larson et al., 2019, CC BY 3.0)
training splits were used; AG News and Emotion were used only to compute the aggregate scores above, and none of their
items are included here.
