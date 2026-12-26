"""Cleffy: Clef's joint schema head on a Qwen4-35B-A3B backbone.

The head, the record collation and the option ordering come unchanged from Cloudflare's joint_schema_model.py
(Apache-2.0, vendored in this package; sha256 0e304cf7...). What differs from Clef:

- The prompt follows Qwen4's own chat format with thinking off (the system turn
  "Reasoning effort is set to off.", then "<think></think>" after the assistant tag).
- Record content (state, field ids, instructions, option ids and descriptions) is tokenized with special tokens
  split, so text such as "<|im_end|>" inside a record can never become a control token. Clef's encoder parses them.
- The backbone is Qwen4MoeForConditionalGeneration. Its n-gram embedding tables (about 38 GB) stay in host RAM;
  the modeling code moves the looked-up rows to the GPU.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

from .joint_schema_model import (QUESTION_TYPES, SYSTEM_PROMPT, EncodedQuestion, EncodedRecord, JointSchemaHead,
                                 collate_records, question_options, render)

__all__ = ["HEAD_CONFIG", "CleffyModel", "add_lora", "collate_records", "encode_record", "load_backbone", "load_head",
           "load_lora", "question_options", "save_head", "save_lora", "set_image_processor"]

PREFIX = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
          f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n")
SUFFIX = "\n<|im_end|>\n<|im_start|>assistant\n<think></think>JOINT SCHEMA DECISIONS:"
# Clef's head shape with Qwen4's hidden size
HEAD_CONFIG = {"hidden_size": 2048, "width": 1024, "routing_layers": 2, "layers": 4, "heads": 16, "feedforward": 4096}


# Qwen4 image tokens (config.json: image_token_id, vision_start_token_id, vision_end_token_id)
IMAGE_TOKEN, VISION_START, VISION_END = 248056, 248053, 248054
_IMAGE_PROCESSOR: Any = None


def set_image_processor(processor: Any) -> None:
    """The Qwen4 image processor (transformers AutoImageProcessor on the model directory), used for records with images."""
    global _IMAGE_PROCESSOR
    _IMAGE_PROCESSOR = processor


def open_image(ref: Any) -> Any:
    """A PIL image from a path (relative paths resolve under $CLEFFY_IMAGE_ROOT), bytes, or an image object."""
    from PIL import Image
    if isinstance(ref, (str, os.PathLike)):
        ref = os.path.join(os.environ.get("CLEFFY_IMAGE_ROOT", ""), str(ref))
        with Image.open(ref) as im:
            return im.convert("RGB")
    if isinstance(ref, (bytes, bytearray)):
        import io
        return Image.open(io.BytesIO(ref)).convert("RGB")
    return ref.convert("RGB")


def image_grid(height: int, width: int) -> tuple[int, int, int]:
    """(t, h, w) patch grid the processor produces for an image of this size (patch 16, merge 2, temporal 2)."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    size = _IMAGE_PROCESSOR.size
    h, w = smart_resize(height, width, factor=32, min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
    return 1, h // 16, w // 16


def _image_ids(tokenizer: Any, record: dict[str, Any]) -> tuple[list[int], dict[str, Any] | None]:
    """Placeholder ids for the record's images (one block per image, then a newline) and the media description."""
    images = list(record.get("images") or [])
    if not images:
        return [], None
    if _IMAGE_PROCESSOR is None:
        raise ValueError("records with images need set_image_processor() first")
    ids, sizes = [], []
    for ref in images:
        width, height = open_image(ref).size
        t, h, w = image_grid(height, width)
        ids += [VISION_START] + [IMAGE_TOKEN] * (t * h * w // 4) + [VISION_END]
        sizes.append((height, width))
    ids += _data(tokenizer, "\n")
    return ids, {"images": images, "mm_token_type_ids": [int(i == IMAGE_TOKEN) for i in ids]}


def load_pixels(records: list[EncodedRecord], device: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """pixel_values and image_grid_thw for a batch, in the order the placeholders appear (records in order, images in order)."""
    pil = [open_image(ref) for r in records if r.media and "images" in r.media for ref in r.media["images"]]
    out = _IMAGE_PROCESSOR(images=pil, return_tensors="pt")
    return out["pixel_values"].to(device), out["image_grid_thw"].to(device)


def _data(tokenizer: Any, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, split_special_tokens=True).input_ids


def _control(tokenizer: Any, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False).input_ids


def encode_record(tokenizer: Any, record: dict[str, Any], max_length: int = 16384) -> EncodedRecord:
    """Clef's encode_record (text only), with the Qwen4 prompt and data tokenized with special tokens split."""
    schema_ids = _data(tokenizer, "\n\nSCHEMA FIELDS:\n")
    questions: list[EncodedQuestion] = []
    for question_index, (question_id, question) in enumerate(record["questions"].items()):
        schema_ids.extend(_data(tokenizer, f"\nFIELD {question_index + 1}\nID: {question_id}\nTYPE: "
                                           f"{question['type']}\nINSTRUCTION: "))
        question_start = len(schema_ids)
        instructions = question.get("instructions")
        if instructions is None or instructions == "":
            instructions = str(question_id)
        schema_ids.extend(_data(tokenizer, render(instructions)))
        question_end = len(schema_ids)
        schema_ids.extend(_data(tokenizer, "\nALLOWED OPTIONS:\n"))
        option_spans, option_ids = [], []
        for option_index, (option_id, description) in enumerate(question_options(question)):
            schema_ids.extend(_data(tokenizer, f"OPTION {option_index + 1}: "))
            option_start = len(schema_ids)
            semantics = {"option_id": option_id}
            if description is not None:
                semantics["description"] = description
            schema_ids.extend(_data(tokenizer, render(semantics)))
            option_spans.append((option_start, len(schema_ids)))
            option_ids.append(option_id)
            schema_ids.extend(_data(tokenizer, "\n"))
        schema_ids.extend(_data(tokenizer, "END FIELD\n"))
        questions.append(EncodedQuestion(question_id=str(question_id), question_type=QUESTION_TYPES[str(question["type"])],
                                         question_span=(question_start, question_end),
                                         option_spans=tuple(option_spans), option_ids=tuple(option_ids)))
    prefix_ids, suffix_ids = _control(tokenizer, PREFIX), _control(tokenizer, SUFFIX)
    image_ids, media = _image_ids(tokenizer, record)
    state_ids = _data(tokenizer, render(record["state"]))
    fixed_length = len(prefix_ids) + len(schema_ids) + len(suffix_ids) + len(image_ids)
    if fixed_length > max_length:
        raise ValueError(f"schema and images require {fixed_length} tokens before state; maximum is {max_length}")
    state_ids = image_ids + state_ids[: max_length - fixed_length]   # images are never truncated
    if media is not None:
        media["token_offset"] = len(prefix_ids)
    offset = len(prefix_ids) + len(state_ids)
    shifted = tuple(EncodedQuestion(question_id=q.question_id, question_type=q.question_type,
                                    question_span=(q.question_span[0] + offset, q.question_span[1] + offset),
                                    option_spans=tuple((s + offset, e + offset) for s, e in q.option_spans),
                                    option_ids=q.option_ids) for q in questions)
    if not shifted:
        raise ValueError("record has no questions")
    return EncodedRecord(input_ids=tuple(prefix_ids + state_ids + schema_ids + suffix_ids), questions=shifted,
                         record_id=str(record.get("id", "unknown")), media=media)


def load_backbone(path: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> Any:
    """Load Qwen4 frozen, in eval mode, with the n-gram tables pinned to host RAM."""
    from transformers import Qwen4MoeForConditionalGeneration

    model = Qwen4MoeForConditionalGeneration.from_pretrained(path, dtype=dtype, device_map="cpu")
    model.config.use_cache = False
    pinned = 0
    for module in model.modules():
        if module.__class__.__name__.endswith("NGramEmbedding"):
            table = module.ngram_embedding
            table._apply = lambda fn, recurse=True, table=table: table   # model.to() leaves it where it is
            pinned += 1
    if device != "cpu" and pinned == 0:
        raise RuntimeError("no n-gram tables found; the full model does not fit on one GPU")
    model.to(device)
    model.requires_grad_(False)
    return model.eval()


def load_head(path: str | Path | None, device: str = "cuda") -> JointSchemaHead:
    """A new head (path None) or a saved one (a directory with joint_head_config.json + joint_head.safetensors)."""
    from safetensors.torch import load_file

    if path is None:
        return JointSchemaHead(**HEAD_CONFIG).to(device)
    path = Path(path)
    head = JointSchemaHead(**json.loads((path / "joint_head_config.json").read_text()))
    head.load_state_dict(load_file(path / "joint_head.safetensors"), strict=True)
    return head.to(device)


def save_head(head: JointSchemaHead, path: str | Path) -> None:
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "joint_head_config.json").write_text(json.dumps(HEAD_CONFIG, indent=2) + "\n")
    save_file({k: v.detach().contiguous().cpu() for k, v in head.state_dict().items()},
              path / "joint_head.safetensors")


def add_lora(backbone: Any, rank: int, alpha: float, first_layer: int = 25) -> list[torch.nn.Parameter]:
    """LoRA on the attention, linear-attention and shared-expert projections of layers first_layer..last, in place
    (no wrapper class), in float32, with gradient checkpointing on. The packed routed-expert weights stay untouched.
    Returns the trainable adapter parameters."""
    from peft import LoraConfig, inject_adapter_in_model

    layers = "|".join(str(i) for i in range(first_layer, backbone.config.text_config.num_hidden_layers))
    pattern = (rf".*language_model\.layers\.({layers})\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
               r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))")
    inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=alpha, target_modules=pattern, lora_dropout=0.0), backbone)
    params = [p for n, p in backbone.named_parameters() if "lora_" in n]
    if not params:
        raise RuntimeError("the LoRA pattern matched no module")
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return params


def save_lora(backbone: Any, path: str | Path, rank: int, alpha: float, first_layer: int) -> None:
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    save_file({n: p.detach().contiguous().cpu() for n, p in backbone.named_parameters() if "lora_" in n},
              path / "lora.safetensors")
    (path / "lora_config.json").write_text(json.dumps({"rank": rank, "alpha": alpha, "first_layer": first_layer}) + "\n")


def load_lora(backbone: Any, path: str | Path) -> None:
    """Load adapter weights saved by save_lora into a backbone that add_lora has already set up."""
    from safetensors.torch import load_file

    saved = load_file(Path(path) / "lora.safetensors")
    names = {n for n, _ in backbone.named_parameters() if "lora_" in n}
    if set(saved) != names:
        raise RuntimeError(f"adapter mismatch: {len(set(saved) ^ names)} differing parameter names")
    with torch.no_grad():
        for n, p in backbone.named_parameters():
            if n in saved:
                p.copy_(saved[n].to(p.device, p.dtype))


def repeat_requests(ids: torch.Tensor, mask: torch.Tensor, repeat: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Each right-padded request written repeat[i] times in a row (1 or 2), padded again on the right."""
    lengths = mask.sum(1).tolist()
    width = max(n * k for n, k in zip(lengths, repeat))
    out = ids.new_full((len(lengths), width), int(ids[0, 0]))   # the padding value does not matter: it is masked
    out_mask = mask.new_zeros((len(lengths), width))
    for i, (n, k) in enumerate(zip(lengths, repeat)):
        out[i, : n * k] = ids[i, :n].repeat(k)
        out_mask[i, : n * k] = 1
    return out, out_mask


def last_reading(hidden: torch.Tensor, mask: torch.Tensor, repeat: list[int]) -> torch.Tensor:
    """The hidden states of each request's last reading, back in the original positions."""
    skip = mask.sum(1) * (torch.tensor(repeat, device=mask.device) - 1)
    index = (torch.arange(mask.shape[1], device=mask.device)[None] + skip[:, None]).clamp_max(hidden.shape[1] - 1)
    return hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))


class CleffyModel(torch.nn.Module):
    """Backbone + head. With a frozen backbone the backbone runs without gradients (phase 2).

    batch["repeat"] (optional, one number per record): 2 makes the backbone read that request twice in a row, and the head
    uses the hidden states of the second reading (arXiv 2309.06275)."""

    def __init__(self, backbone: Any, head: JointSchemaHead, train_backbone: bool = False) -> None:
        super().__init__()
        self.backbone, self.head, self.train_backbone = backbone, head, train_backbone

    def forward(self, batch: dict[str, Any]) -> list[list[torch.Tensor]]:
        text_model = self.backbone.model.language_model
        media = batch.get("media") or {}
        repeat = batch.get("repeat")
        if repeat and max(repeat) > 1 and "mm_token_type_ids" in media:
            raise ValueError("reading twice is not implemented for records with images")
        with torch.set_grad_enabled(self.train_backbone and torch.is_grad_enabled()):
            if "mm_token_type_ids" in media:   # at least one record has images: the full model merges vision features
                pixel_values, grid = load_pixels(batch["records"], batch["input_ids"].device)
                hidden = self.backbone.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                             pixel_values=pixel_values, image_grid_thw=grid,
                                             mm_token_type_ids=media["mm_token_type_ids"],
                                             use_cache=False, return_dict=True).last_hidden_state
            else:
                ids, mask = batch["input_ids"], batch["attention_mask"]
                if repeat:
                    ids, mask = repeat_requests(ids, mask, repeat)
                hidden = text_model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
                if repeat:
                    hidden = last_reading(hidden, batch["attention_mask"], repeat)
        head_dtype = next(self.head.parameters()).dtype
        lexical = self.backbone.get_output_embeddings().weight
        return self.head(hidden.to(head_dtype), batch["input_ids"], batch["attention_mask"], batch["records"],
                         _RowCast(lexical, head_dtype))


class _RowCast:
    """Index rows of a (large, bf16) matrix and cast only those rows: the head reads output_embedding_weight[ids]."""

    def __init__(self, weight: torch.Tensor, dtype: torch.dtype) -> None:
        self.weight, self.dtype = weight, dtype

    def __getitem__(self, index: Any) -> torch.Tensor:
        return self.weight[index].to(self.dtype)
