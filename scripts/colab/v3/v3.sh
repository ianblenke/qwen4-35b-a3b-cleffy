# Cleffy v3 on a G4 runtime: continue from the published v2 head and adapter, with Clef-2 as the only teacher (its labels sit in the
# clef-flash slot of out/, clef.jsonl is absent). Mix: a larger text replay (Clef-2 targets) plus fewer image records than v2.
# Generate the image data, smoke test, train. Resumable (train_head.py resumes from v3-run/ckpt). RUN-DONE in run_v3.log at the end.
cd /content && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CLEFFY_IMAGE_ROOT=/content/v3data/img
TASKS=ag_news,banking77,clinc150,emotion,ui,visual,ag_news_img,banking77_img,clinc150_img,emotion_img
(
  echo "=== v3 start $(date +%T)"
  if [ ! -f v3data/.done ]; then
    python -I build_v2.py v3data --records records.jsonl --labels out --eval eval-v2 --n-text ${V3_N_TEXT:-10000} --n-ui ${V3_N_UI:-6000} --n-visual ${V3_N_VIS:-4000} || exit 1
    touch v3data/.done
  fi
  mkdir -p mix/labels mix/eval
  python -I mix_v2.py records.jsonl v3data/records-v2.jsonl mix/records.jsonl --replay ${V3_REPLAY:-40000} || exit 1
  cat out/clef-flash.jsonl v3data/labels-v2/clef-flash.jsonl > mix/labels/clef-flash.jsonl
  cp eval-v2/*.jsonl mix/eval/ && cp v3data/eval-v2img/*.jsonl mix/eval/
  COMMON="--head-init v2w/head --lora-init v2w/lora --lora-rank 256 --lora-from 25 --lr 5e-5 --lora-lr 5e-5 --warmup 100 --cons 0.5 --budget 16384 --heldout-max 1000 --unseen unseen.jsonl --eval-tasks $TASKS"
  if [ ! -f smoke.ok ]; then
    echo "=== smoke $(date +%T)"
    python -I train_head.py models/qwen4 mix/records.jsonl mix/labels mix/eval smoke-run --limit 400 --epochs 1 --eval-limit 12 --max-hours 0.4 $COMMON --ckpt-every 600 || { echo SMOKE-FAILED; exit 1; }
    touch smoke.ok; echo SMOKE-OK
  fi
  echo "=== train $(date +%T)"
  python -I train_head.py models/qwen4 mix/records.jsonl mix/labels mix/eval v3-run --epochs ${V3_EPOCHS:-1.0} --eval-limit 300 --eval-every 90 \
    --ckpt-every 30 --max-hours ${V3_HOURS:-12} --save-probs $COMMON || { echo TRAIN-FAILED; exit 1; }
  echo TRAIN-FINISHED
  echo ALL-FINISHED
) >> v3.log 2>&1 || echo FAILED >> run_v3.log
echo RUN-DONE >> run_v3.log
