#!/bin/bash
# v4 on one G4: a short test of memory and speed, v3 on the new list test, one epoch over work/v4/full/mix.jsonl from the v3 weights (known answers; 80% of the records read twice), then all scores,
# reading twice (v4t) and once (v4). Every stage leaves a marker and training resumes from its checkpoint, so a rerun continues.
QREV=849378c8db0d4537b7c6731738147378729d8920
unset UV_SYSTEM_PYTHON; cd /content; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p models logs ok eval-v2 out labels; say(){ echo "=== $(date +%T) $*"; }; die(){ say "JOB-FAILED $*"; echo "RUN-DONE failed"; exit 1; }
stage(){ local n=$1; shift; [ -f ok/$n ] && { say "$n already done"; return 0; }; say "$n start"; if "$@" > logs/$n.log 2>&1; then touch ok/$n; say "$n ok"; else say "$n FAILED"; tail -6 logs/$n.log | cut -c1-300; return 1; fi; }
unpack(){ sha256sum -c data.sha256 && tar xzf data.tgz && cat v3w.part-* > v3w.tgz && sha256sum -c v3w.tgz.sha256 && tar xzf v3w.tgz && ls -la v3w/head v3w/lora && for t in ag_news banking77 clinc150 emotion; do mv -f data/$t.jsonl eval-v2/ || return 1; done && cp data/eval-v2.sha256 . && sha256sum -c eval-v2.sha256 && cp data/labels-replay.jsonl labels/clef-flash.jsonl; }
base(){ pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; pip -q install "huggingface_hub>=1.5" && pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors "peft==0.22.0" pillow && pip -q install -c constraints.txt flash-linear-attention && python -c "from transformers import Qwen4MoeForConditionalGeneration; import peft, cleffy.model; print('IMPORT-OK', peft.__version__)"; }
getm(){ python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen4-35B-A3B', revision='$QREV', local_dir='models/qwen4', max_workers=16)"; }
score(){ HF_HUB_OFFLINE=1 python -I score_sets.py models/qwen4 out --sets lists=data/lists-heldout.jsonl index=data/index.jsonl heldout=data/broad-heldout.jsonl unseen=data/unseen.jsonl ag_news=eval-v2/ag_news.jsonl banking77=eval-v2/banking77.jsonl clinc150=eval-v2/clinc150.jsonl emotion=eval-v2/emotion.jsonl "$@"; }
COMMON="--head-init v3w/head --lora-init v3w/lora --lora-rank 256 --lora-from 25 --lr 5e-5 --lora-lr 5e-5 --warmup 100 --cons 0.5 --budget 8192 --accum 2 --twice 0.8 --heldout-max 1000 --eval-tasks banking77 --eval-limit 20"
smoke(){ HF_HUB_OFFLINE=1 python -I train_head.py models/qwen4 data/smoke.jsonl labels eval-v2 run-smoke $COMMON --epochs 1 --ckpt-every 600 --max-hours 0.15 && rm -rf run-smoke; }
train(){ HF_HUB_OFFLINE=1 python -I train_head.py models/qwen4 data/mix.jsonl labels eval-v2 run-v4 $COMMON --epochs 1 --ckpt-every 30 --max-hours ${TRAIN_HOURS:-12.5}; }

stage unpack unpack || die unpack
stage base base || die base
stage get-qwen4 getm || die get-qwen4
stage smoke smoke || die smoke; grep -E "tok/s" logs/smoke.log | tail -2
stage score-v3 score --weights v3=v3w v3t=v3w --twice v3t --only v3:lists v3t:lists || die score-v3; grep "=== scored" logs/score-v3.log
stage train train || die train; grep "TRAIN-DONE" logs/train.log
stage score-v4 score --weights v4t=run-v4 v4=run-v4 --twice v4t || die score-v4; grep "=== scored" logs/score-v4.log
say "RUN-DONE ok"
