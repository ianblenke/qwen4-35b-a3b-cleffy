#!/bin/bash
# v4 trial on one G4: karpo labels, v3 baseline, arm A (known answers), arm B (known answers + karpo), scores. Every stage leaves a marker, so a rerun continues.
KARPO=b43dd9cdea6c98399ef755b9a1ca32643d1ea1a3; KREV=1058445af377a288a9f0100adae06bd577ef9ce2; QREV=849378c8db0d4537b7c6731738147378729d8920
unset UV_SYSTEM_PYTHON   # Colab sets it, and uv then installs into the system Python instead of the active environment
cd /content; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p models logs ok eval-v2 out labels-A labels-B; say(){ echo "=== $(date +%T) $*"; }; die(){ say "JOB-FAILED $*"; echo "RUN-DONE failed"; exit 1; }
stage(){ local n=$1; shift; [ -f ok/$n ] && { say "$n already done"; return 0; }; say "$n start"; if "$@" > logs/$n.log 2>&1; then touch ok/$n; say "$n ok"; else say "$n FAILED"; tail -6 logs/$n.log | cut -c1-300; return 1; fi; }
unpack(){ sha256sum -c data.sha256 && tar xzf data.tgz && cat v3w.part-* > v3w.tgz && sha256sum -c v3w.tgz.sha256 && tar xzf v3w.tgz && ls -la v3w/head v3w/lora && for t in ag_news banking77 clinc150 emotion; do mv -f data/$t.jsonl eval-v2/ || return 1; done && cp data/eval-v2.sha256 . && sha256sum -c eval-v2.sha256 && cp data/labels-replay.jsonl labels-A/clef-flash.jsonl; }
base(){ pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; pip -q install uv "huggingface_hub>=1.5" && pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors "peft==0.22.0" pillow && pip -q install -c constraints.txt flash-linear-attention && python -c "from transformers import Qwen4MoeForConditionalGeneration; import peft, cleffy.model; print('IMPORT-OK', peft.__version__)"; }
getm(){ python -c "from huggingface_hub import snapshot_download as d; d('$1', revision='$2', local_dir='models/$3', max_workers=16)"; }
karpoenv(){ rm -rf e-karpo; uv venv -q --python 3.12 e-karpo && . e-karpo/bin/activate && curl -sfL https://raw.githubusercontent.com/machinepulse-ai/karpo-decision/$KARPO/requirements-serve.txt -o k-req.txt && uv pip install -q --index-strategy unsafe-best-match -r k-req.txt && uv pip install -q --no-deps "karpo-decision @ git+https://github.com/machinepulse-ai/karpo-decision@$KARPO" && python -c "import torch, karpo_decision, sys; print(sys.version, torch.__version__)"; }
label(){ ( . e-karpo/bin/activate; exec setsid torchrun --standalone --nproc_per_node 1 -m karpo_decision.serve.server --checkpoint models/karpo --port 8001 ) > logs/srv-karpo.log 2>&1 & local pid=$! r=1
  for i in $(seq 1 120); do for p in healthz health ping; do curl -sf -m 3 http://127.0.0.1:8001/$p >/dev/null && break 2; done; kill -0 $pid 2>/dev/null || break; sleep 5; done
  python label_http.py http://127.0.0.1:8001 data/broad-heldout.jsonl karpo-heldout.jsonl --workers 8 && python label_http.py http://127.0.0.1:8001 data/mix.jsonl karpo-broad.jsonl --workers 8 && [ $(wc -l < karpo-broad.jsonl) -ge 26700 ] && r=0
  pkill -g $(ps -o pgid= $pid | tr -d ' ') 2>/dev/null; sleep 8; nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null; sleep 5; return $r; }
SETS="index=data/index.jsonl heldout=data/broad-heldout.jsonl unseen=data/unseen.jsonl ag_news=eval-v2/ag_news.jsonl banking77=eval-v2/banking77.jsonl clinc150=eval-v2/clinc150.jsonl emotion=eval-v2/emotion.jsonl"
score(){ HF_HUB_OFFLINE=1 python -I score_sets.py models/qwen4 out --sets $SETS --weights "$@"; }
COMMON="--head-init v3w/head --lora-init v3w/lora --lora-rank 256 --lora-from 25 --lr 5e-5 --lora-lr 5e-5 --warmup 100 --cons 0.5 --budget 8192 --heldout-max 1000 --eval-tasks banking77 --eval-limit 20"
train(){ HF_HUB_OFFLINE=1 python -I train_head.py models/qwen4 data/mix.jsonl labels-$1 eval-v2 run-$1 $COMMON --epochs 1 --ckpt-every 30 --max-hours 2.6; }
smoke(){ HF_HUB_OFFLINE=1 python -I train_head.py models/qwen4 data/mix.jsonl labels-B eval-v2 run-smoke $COMMON --limit 1500 --epochs 1 --ckpt-every 600 --max-hours 0.1 && rm -rf run-smoke; }

stage unpack unpack || die unpack
stage base base || die base
( stage get-qwen4 getm Qwen/Qwen4-35B-A3B $QREV qwen4 ) & Q=$!
stage get-karpo getm MachinePulseAI/karpo-decision-31B $KREV karpo || die get-karpo
stage karpo-env karpoenv || die karpo-env
stage label label || die label
grep -hE "LABEL" logs/label.log | cut -c1-300; rm -rf models/karpo e-karpo; cat labels-A/clef-flash.jsonl karpo-broad.jsonl > labels-B/clef-flash.jsonl
wait $Q; [ -f ok/get-qwen4 ] || die get-qwen4
stage score-v3 score v3=v3w --only v3:index,heldout,unseen,ag_news,emotion || die score-v3; grep "=== scored" logs/score-v3.log
stage smoke smoke || die smoke; grep -E "tok/s" logs/smoke.log | tail -1
for arm in A B; do stage train-$arm train $arm || die train-$arm; grep -E "TRAIN-DONE" logs/train-$arm.log; stage score-$arm score $arm=run-$arm || die score-$arm; done
say "RUN-DONE ok"
