# Scores the trained Cleffy v3 head and adapter on the FULL evaluation sets (text eval-v2, rendered and synthetic image sets, unseen sets)
# and saves every item's probabilities and the held-out slice for the temperature fit. No training (--epochs 0). The data and mix are rebuilt
# exactly as in training (same seeds and counts). RUN-DONE in run_s.log at the end.
cd /content && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CLEFFY_IMAGE_ROOT=/content/v3data/img
TASKS=ag_news,banking77,clinc150,emotion,ui,visual,ag_news_img,banking77_img,clinc150_img,emotion_img
(
  echo "=== score start $(date +%T)"
  if [ ! -f v3data/.done ]; then
    python -I build_v2.py v3data --records records.jsonl --labels out --eval eval-v2 --n-text 10000 --n-ui 6000 --n-visual 4000 || exit 1
    touch v3data/.done
  fi
  mkdir -p mix/labels mix/eval
  python -I mix_v2.py records.jsonl v3data/records-v2.jsonl mix/records.jsonl --replay 40000 || exit 1
  cat out/clef-flash.jsonl v3data/labels-v2/clef-flash.jsonl > mix/labels/clef-flash.jsonl
  cp eval-v2/*.jsonl mix/eval/ && cp v3data/eval-v2img/*.jsonl mix/eval/
  echo "=== score $(date +%T)"
  python -I train_head.py models/qwen4 mix/records.jsonl mix/labels mix/eval v3-score --epochs 0 --head-init v3w/head --lora-init v3w/lora \
    --lora-rank 256 --lora-from 25 --cons 0.5 --budget 16384 --heldout-max 1000 --unseen unseen.jsonl --eval-tasks $TASKS --save-probs || { echo SCORE-FAILED; exit 1; }
  echo SCORE-FINISHED
) >> score_s.log 2>&1 || echo FAILED >> run_s.log
echo RUN-DONE >> run_s.log
