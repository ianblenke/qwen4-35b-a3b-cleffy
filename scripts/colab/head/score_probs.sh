# Re-scores the phase-3 weights (no training) on the held-out slice, eval-v2 and the unseen sets and saves every item's
# probabilities (p3-probs/probs.jsonl), for fitting a temperature per question type.
cd /content && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(
  python -I train_head.py models/qwen4 records.jsonl out eval-v2 p3-probs --epochs 0 --head-init out/phase3/full/head \
    --lora-init out/phase3/full/lora --lora-rank 256 --lora-from 25 --cons 0.5 --budget 16384 --heldout-max 1000 \
    --unseen unseen.jsonl --save-probs || exit 1
  echo PROBS-FINISHED
) >> probs.log 2>&1 || echo FAILED >> run2.log
echo RUN-DONE >> run2.log
