# Cleffy v2 on a G4 runtime: generate the image data, mix with a v1 replay sample, smoke test, train from the phase-3b
# weights, then score both teachers on the same image evaluation sets. Resumable (train_head.py resumes from v2-run/ckpt).
# Stages write markers to /content/v2.log; RUN-DONE in run_v2.log at the end.
cd /content && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CLEFFY_IMAGE_ROOT=/content/v2data/img
TASKS=ag_news,banking77,clinc150,emotion,ui,visual,ag_news_img,banking77_img,clinc150_img,emotion_img
(
  echo "=== v2 start $(date +%T)"
  if [ ! -f v2data/.done ]; then
    python -I build_v2.py v2data --records records.jsonl --labels out --eval eval-v2 --n-text ${V2_N_TEXT:-14000} --n-ui ${V2_N_UI:-14000} --n-visual ${V2_N_VIS:-7000} || exit 1
    touch v2data/.done
  fi
  mkdir -p mix/labels mix/eval
  python -I mix_v2.py records.jsonl v2data/records-v2.jsonl mix/records.jsonl --replay ${V2_REPLAY:-16000} || exit 1
  for t in clef-flash clef; do cat out/$t.jsonl v2data/labels-v2/$t.jsonl > mix/labels/$t.jsonl; done
  cp eval-v2/*.jsonl mix/eval/ && cp v2data/eval-v2img/*.jsonl mix/eval/
  COMMON="--head-init p3b/head --lora-init p3b/lora --lora-rank 256 --lora-from 25 --lr 5e-5 --lora-lr 5e-5 --warmup 100 --cons 0.5 --budget 16384 --heldout-max 1000 --unseen unseen.jsonl --eval-tasks $TASKS"
  if [ ! -f smoke.ok ]; then
    echo "=== smoke $(date +%T)"
    python -I train_head.py models/qwen4 mix/records.jsonl mix/labels mix/eval smoke-run --limit 400 --epochs 1 --eval-limit 12 --max-hours 0.4 $COMMON --ckpt-every 600 || { echo SMOKE-FAILED; exit 1; }
    touch smoke.ok; echo SMOKE-OK
  fi
  echo "=== train $(date +%T)"
  python -I train_head.py models/qwen4 mix/records.jsonl mix/labels mix/eval v2-run --epochs ${V2_EPOCHS:-1.0} --eval-limit 300 --eval-every 90 \
    --ckpt-every 30 --max-hours ${V2_HOURS:-15} --save-probs $COMMON || { echo TRAIN-FAILED; exit 1; }
  echo TRAIN-FINISHED
  if [ -n "$V2_TEACHERS" ]; then
    for t in clef-flash clef; do
      [ -d models/$t ] || HF_HUB_OFFLINE=0 hf download Cloudflare/$t --local-dir models/$t --quiet || continue
      python -I teacher_eval_img.py models/$t v2data/eval-v2img v2data/img teacher-img-$t --limit 300 --batch 4 || echo TEACHER-FAILED-$t
    done
  fi
  echo ALL-FINISHED
) >> v2.log 2>&1 || echo FAILED >> run_v2.log
echo RUN-DONE >> run_v2.log
