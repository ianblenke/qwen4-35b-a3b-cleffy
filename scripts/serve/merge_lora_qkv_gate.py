"""Rewrites a llama.cpp LoRA GGUF (convert_lora_to_gguf.py output for Qwen4Exp) so that the linear-attention pair
blk.N.attn_qkv / blk.N.attn_gate becomes blk.N.attn_qkv_gate, the merged [qkv | gate] weight that the Unsloth and
convert_hf_to_gguf.py base GGUFs store. The two adapters become one of rank 2r: A = [A_qkv ; A_gate] stacked, B block
diagonal. llama.cpp scales every LoRA tensor by alpha / rank, so B is multiplied by 2r / alpha_rank to keep the delta
identical to the unmerged pair (here r = 256, alpha = 256: rank 512 gets B x 2).

usage: python merge_lora_qkv_gate.py in.gguf out.gguf [llama.cpp/gguf-py]
"""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else "gguf-py")
import gguf

src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
alpha = float(r.fields["adapter.lora.alpha"].parts[-1][0])
arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
tens = {t.name: np.array(t.data) for t in r.tensors}  # numpy rows follow the GGUF dim order reversed

w = gguf.GGUFWriter(dst, arch)
w.add_type(gguf.GGUFType.ADAPTER)
w.add_string(gguf.Keys.Adapter.TYPE, "lora")
w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)

done, merged = set(), 0
for name in tens:
    m = re.fullmatch(r"blk\.(\d+)\.attn_qkv\.weight\.lora_a", name)
    if not m:
        continue
    n = m.group(1)
    a1, b1 = tens[f"blk.{n}.attn_qkv.weight.lora_a"], tens[f"blk.{n}.attn_qkv.weight.lora_b"]
    a2, b2 = tens[f"blk.{n}.attn_gate.weight.lora_a"], tens[f"blk.{n}.attn_gate.weight.lora_b"]
    r1, r2 = a1.shape[0], a2.shape[0]
    assert a1.shape[1] == a2.shape[1] and b1.shape[1] == r1 and b2.shape[1] == r2
    rank = r1 + r2
    # delta of the unmerged pair: (alpha/r1) B1 A1 and (alpha/r2) B2 A2; the merged tensor gets scale alpha/rank
    bm = np.zeros((b1.shape[0] + b2.shape[0], rank), dtype=np.float32)
    bm[:b1.shape[0], :r1] = b1.astype(np.float32) * (rank / r1)
    bm[b1.shape[0]:, r1:] = b2.astype(np.float32) * (rank / r2)
    assert np.abs(bm).max() < 65000
    w.add_tensor(f"blk.{n}.attn_qkv_gate.weight.lora_a", np.concatenate([a1, a2], 0).astype(np.float16))
    w.add_tensor(f"blk.{n}.attn_qkv_gate.weight.lora_b", bm.astype(np.float16))
    done |= {f"blk.{n}.attn_qkv.weight.lora_a", f"blk.{n}.attn_qkv.weight.lora_b",
             f"blk.{n}.attn_gate.weight.lora_a", f"blk.{n}.attn_gate.weight.lora_b"}
    merged += 1
for name, data in tens.items():
    if name not in done:
        w.add_tensor(name, data)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"merged {merged} linear-attention layers, wrote {len(tens) - len(done) + 2 * merged} tensors to {dst}")
