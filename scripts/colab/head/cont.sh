# Phase-3 continuation: a second pass over the training data, starting from the phase-3 head and adapter (warm restart,
# half the peak learning rate, a different batch order). Resumable from /content/p3-cont/ckpt; capped at CONT_HOURS so it and
# its final evaluation end before Colab's 24 h runtime limit.
cd /content && mkdir -p out/phase3b && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(
  echo "=== continuation $(date +%T)"
  python -I train_head.py models/qwen4 records.jsonl out eval-v2 p3-cont --epochs ${CONT_EPOCHS:-0.8} \
    --head-init out/phase3/full/head --lora-init out/phase3/full/lora --lora-rank 256 --lora-from 25 \
    --lr 5e-5 --lora-lr 5e-5 --warmup 100 --order-seed 1 --cons 0.5 --budget 16384 --heldout-max 1000 --unseen unseen.jsonl \
    --eval-every 120 --ckpt-every 30 --max-hours ${CONT_HOURS:-15.5} --save-probs || exit 1
  cp -r p3-cont/summary.json p3-cont/evals.jsonl p3-cont/probs.jsonl p3-cont/head p3-cont/lora out/phase3b/
  echo CONT-FINISHED
) >> cont.log 2>&1 || echo FAILED >> run3.log
echo RUN-DONE >> run3.log
