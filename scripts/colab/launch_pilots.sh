#!/bin/bash
# Phase-3 preparation (teachers on the unseen set, phase-2 head on both sets, rank-64 and rank-256 pilots) in the kept
# cleffy1 runtime, watched by the cleffy1-sup2 supervisor. PILOT_EPOCHS (default 0.06) sets the pilot length.
CB=$HOME/.local/bin/colab-headless; S=cleffy1; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/head
log(){ echo "$(date '+%F %T') $*"; }
cd "$W" || exit 1
[ -f unseen.jsonl ] || { log "stage unseen.jsonl first (build_unseen.py output)"; exit 1; }
cp "$R"/scripts/colab/head/pilots.sh "$R"/scripts/colab/head/go_pilots.py "$R"/scripts/train_head.py "$R"/scripts/unseen_metrics.py \
   "$R"/scripts/score_labels.py "$R"/scripts/teacher_eval.py "$R"/scripts/label.py . || exit 1
mkdir -p cleffy && cp "$R"/cleffy/*.py cleffy/ || exit 1
$CB sessions 2>&1 | grep -q $S || { log "no $S runtime"; exit 1; }
SUP=${SUP:-cleffy1-sup2}
systemctl --user is-active -q "$SUP" || { log "supervisor $SUP is not running"; exit 1; }
timeout 300 $CB exec -s $S -f busy.py --timeout 200 2>&1 | grep -q "@@idle" || { log "the runtime is still running something"; exit 1; }
up(){ for t in 1 2 3; do r=$(timeout 600 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
for f in unseen.jsonl pilots.sh go_pilots.py train_head.py unseen_metrics.py score_labels.py teacher_eval.py label.py; do up $f /content/$f; done
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
if [ -n "$PILOT_EPOCHS" ]; then
  python3 -c 'import os; print("import os\nos.environ[\"PILOT_EPOCHS\"] = " + repr(os.environ["PILOT_EPOCHS"]))' > go_pilots_env.py
  cat go_pilots.py >> go_pilots_env.py; GO=go_pilots_env.py
else GO=go_pilots.py; fi
timeout 300 $CB exec -s $S -f $GO --timeout 200 2>&1 | tail -2
log "pilots started; the supervisor watches them"
