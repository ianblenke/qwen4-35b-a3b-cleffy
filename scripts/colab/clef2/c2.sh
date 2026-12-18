# Clef-2 on the same evaluation sets as the Cleffy v2 teachers: text (eval-v2, both variants), the unseen set, and the synthetic
# plus rendered image sets. Each stage is skipped if its output exists. RUN-DONE in run_c2.log at the end.
cd /content && export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CLEF_OFFLOAD_NGRAM=1
(
  echo "=== c2 start $(date +%T)"
  if [ ! -f v2data/.done ]; then   # evaluation images only: eval sets use their own seed, independent of the training counts
    : > empty.jsonl
    python -I build_v2.py v2data --records empty.jsonl --eval eval-v2 --n-text 0 --n-ui 0 --n-visual 0 || exit 1
    touch v2data/.done
  fi
  [ -f clef2-text/summary.json ] && grep -q emotion clef2-text/summary.json || python -I teacher_eval.py models/clef2 eval-v2 clef2-text --batch 8 || echo TEXT-FAILED
  echo "=== unseen $(date +%T)"
  [ -f clef2-unseen.json ] || { python -I label.py models/clef2 unseen.jsonl clef2-unseen.jsonl --budget 32768 && python -I score_labels.py unseen.jsonl clef2-unseen.jsonl clef2-unseen.json; } || echo UNSEEN-FAILED
  echo "=== images $(date +%T)"
  [ -f clef2-img/summary.json ] && grep -q emotion_img clef2-img/summary.json || python -I teacher_eval_img.py models/clef2 v2data/eval-v2img v2data/img clef2-img --limit 300 --batch 4 || echo IMG-FAILED
  echo ALL-FINISHED
) >> c2.log 2>&1 || echo FAILED >> run_c2.log
echo RUN-DONE >> run_c2.log
