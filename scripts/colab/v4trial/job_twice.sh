#!/bin/bash
# (Ran at commit 7a788d5, where --budget counted the doubled tokens.) Arm A (known answers) reading each request twice, on the index sample, the held-out sources and the unseen set. AG News is also read once, to show this runtime repeats the trial's numbers.
QREV=849378c8db0d4537b7c6731738147378729d8920
unset UV_SYSTEM_PYTHON; cd /content; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p models logs ok out; say(){ echo "=== $(date +%T) $*"; }; die(){ say "JOB-FAILED $*"; echo "RUN-DONE failed"; exit 1; }
stage(){ local n=$1; shift; [ -f ok/$n ] && { say "$n already done"; return 0; }; say "$n start"; if "$@" > logs/$n.log 2>&1; then touch ok/$n; say "$n ok"; else say "$n FAILED"; tail -6 logs/$n.log | cut -c1-300; return 1; fi; }
unpack(){ sha256sum -c data.sha256 && tar xzf data.tgz && cat w.part-* > w.tgz && sha256sum -c w.tgz.sha256 && tar xzf w.tgz && ls -la wA/head wA/lora; }
base(){ pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; pip -q install "huggingface_hub>=1.5" && pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors "peft==0.22.0" pillow && pip -q install -c constraints.txt flash-linear-attention && python -c "from transformers import Qwen4MoeForConditionalGeneration; import peft, cleffy.model; print('IMPORT-OK', peft.__version__)"; }
getm(){ python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen4-35B-A3B', revision='$QREV', local_dir='models/qwen4', max_workers=16)"; }
score(){ HF_HUB_OFFLINE=1 python -I score_sets.py models/qwen4 out --sets heldout=data/broad-heldout.jsonl index=data/index.jsonl unseen=data/unseen.jsonl ag_news=data/ag_news.jsonl --weights Acheck=wA A2=wA --twice A2 --only Acheck:ag_news --budget 32768; }
stage unpack unpack || die unpack
stage base base || die base
stage get-qwen4 getm || die get-qwen4
stage score score || die score
grep "=== scored" logs/score.log; say "RUN-DONE ok"
