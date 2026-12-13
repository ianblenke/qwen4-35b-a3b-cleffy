# Scores the saved final checkpoint of the continuation run (step 9064 of 9452; no training): held-out slice, eval-v2, unseen sets,
# every item's probabilities. Written to p3b-score/ (summary.json, evals.jsonl, probs.jsonl).
cd /content && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(
  python -I train_head.py models/qwen4 records.jsonl out eval-v2 p3b-score --epochs 0 --head-init out/phase3b/head \
    --lora-init out/phase3b/lora --lora-rank 256 --lora-from 25 --cons 0.5 --budget 16384 --heldout-max 1000 \
    --unseen unseen.jsonl --save-probs || exit 1
  echo SCORE-FINISHED
) >> score.log 2>&1 || echo FAILED >> run4.log
echo RUN-DONE >> run4.log
