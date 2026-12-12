# Phase-3 full run in the kept cleffy2 runtime. Stage A re-scores the rank-256 pilot on the whole eval-v2 set (resumes the
# pilot's checkpoint at its last step, so no training happens; skipped once done). Stage B trains rank 256 for
# FULL_EPOCHS of an epoch from the phase-2 head, resumable from /content/p3-full/ckpt, capped at FULL_HOURS hours so that
# it and its final evaluation end before Colab's 24 h runtime limit.
cd /content && mkdir -p out/phase3 && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--head-init out/p2/head --lr 1e-4 --lora-rank 256 --lora-from 25 --lora-lr 1e-4 --cons 0.5 --budget 16384 --heldout-max 1000 --unseen unseen.jsonl"
(
  if [ ! -f .r256full-done ]; then
    echo "=== pilot r256 on the full eval-v2 $(date +%T)"
    python -I train_head.py models/qwen4 records.jsonl out eval-v2 p3-r256 --epochs 0.06 $COMMON --max-hours 2.5 || exit 1
    mkdir -p out/phase3/r256full && cp p3-r256/summary.json out/phase3/r256full/ && touch .r256full-done
  fi
  echo "=== full run $(date +%T)"
  python -I train_head.py models/qwen4 records.jsonl out eval-v2 p3-full --epochs ${FULL_EPOCHS:-0.8} $COMMON \
    --eval-every 120 --ckpt-every 30 --max-hours ${FULL_HOURS:-15.5} || exit 1
  mkdir -p out/phase3/full && cp -r p3-full/summary.json p3-full/evals.jsonl p3-full/head p3-full/lora out/phase3/full/
  echo FULL-FINISHED
) >> label.log 2>&1 || echo FAILED >> run.log
echo RUN-DONE >> run.log
