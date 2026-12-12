# Phase 3 preparation in the kept cleffy1 runtime, one stage after another, all output appended to label.log:
#   1. both teachers on the unseen set, scored (what a teacher gets on records it could not have trained on)
#   2. the phase-2 head on eval-v2 and the unseen set (no training: --epochs 0)
#   3. two LoRA pilots from the phase-2 head, rank 64 and rank 256, each PILOT_EPOCHS of an epoch
# Results land in out/phase3/ for the supervisor to bring home.
cd /content && mkdir -p out/phase3 && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E=${PILOT_EPOCHS:-0.06}
stage() { echo "=== $* $(date +%T)"; }
(
  for t in clef-flash clef; do
    stage teacher $t on unseen
    python -I label.py models/$t unseen.jsonl out/phase3/unseen-$t.jsonl --budget 65536 &&
    python -I score_labels.py unseen.jsonl out/phase3/unseen-$t.jsonl out/phase3/unseen-$t.json || exit 1
  done
  stage phase-2 head on eval-v2 and unseen
  python -I train_head.py models/qwen4 records.jsonl out eval-v2 p3-p2eval --epochs 0 --limit 2000 --head-init out/p2/head \
    --unseen unseen.jsonl --budget 32768 || exit 1
  mkdir -p out/phase3/p2eval && cp p3-p2eval/summary.json out/phase3/p2eval/
  for r in 64 256; do
    stage pilot rank $r
    python -I train_head.py models/qwen4 records.jsonl out eval-v2 p3-r$r --epochs $E --head-init out/p2/head --lr 1e-4 \
      --lora-rank $r --lora-from 25 --lora-lr 1e-4 --cons 0.5 --budget 16384 --heldout-max 1000 --eval-limit 150 \
      --unseen unseen.jsonl --max-hours 2.5 || exit 1
    mkdir -p out/phase3/r$r && cp p3-r$r/summary.json p3-r$r/evals.jsonl out/phase3/r$r/
  done
  echo PILOTS-FINISHED
) >> label.log 2>&1 || echo FAILED >> run.log
echo RUN-DONE >> run.log
