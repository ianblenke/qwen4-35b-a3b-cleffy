#!/bin/bash
# Allocates a G4, uploads inputs and the saved final checkpoint (stage dir cont-stage2), sets up, scores it, and FETCHES the results
# before exiting (the first continuation attempt's results were lost because the runtime vanished before the fetch).
CB=$HOME/.local/bin/colab-headless; S=cleffy4; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/p3; D=$R/scripts/colab/score; OUT=$W/out-score
log(){ echo "$(date '+%F %T') $*"; }
cd "$W" || exit 1; mkdir -p $OUT
for i in $(seq 1 100); do
  r=$(timeout 300 $CB new -s $S --gpu G4 2>&1); echo "$r" | tail -2 | cut -c1-200
  $CB sessions 2>&1 | grep -q $S && break
  log "no allocation yet ($i)"; sleep 240
done
$CB sessions 2>&1 | grep -q $S || { log "ALLOCATION FAILED"; exit 1; }
log "session $S present"
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
printf 'import os\nos.makedirs("/content/cleffy", exist_ok=True)\nprint("@@ok")\n' > mkdir_p3.py
timeout 300 $CB exec -s $S -f mkdir_p3.py --timeout 200 2>&1 | grep -q "@@ok" || { log "could not create /content/cleffy"; exit 1; }
for f in records.part-* records.gz.sha256 records.sha256 state.part-* state.tgz.sha256 ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl \
         eval-v2.sha256 unseen.jsonl train_head.py unseen_metrics.py teacher_eval.py; do up $f /content/$f; done
for f in cont-stage2/p3w.part-* cont-stage2/p3w.tgz.sha256; do up $f /content/$(basename $f); done
up $D/setup_score.sh /content/setup_score.sh; up $D/score.sh /content/score.sh
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
timeout 120 $CB exec -s $S -f $D/start_score.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 90); do
  out=$(timeout 300 $CB exec -s $S -f $D/poll_score.py --timeout 200 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 60
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
log "setup done"
timeout 120 $CB exec -s $S -f $D/go_score.py --timeout 100 2>&1 | tail -2
log "scoring started"
while true; do
  sleep 300
  out=$(timeout 200 $CB exec -s $S -f $D/status_score.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | tail -3 | tr '\n' '|' | cut -c1-300)"
  echo "$out" | grep -qE "Session .* not found" && { log "SESSION GONE"; exit 1; }
  echo "$out" | grep -qE "^FAILED" && { log "FAILED"; echo "$out" | tail -8; exit 1; }
  echo "$out" | grep -q "^RUN-DONE" && break
done
log "run ended; fetching"
timeout 300 $CB exec -s $S -f $D/pack_score.py --timeout 250 2>&1 | tail -3
for t in 1 2 3 4 5; do
  timeout 1500 $CB download -s $S /content/score-out.tgz $OUT/score-out.tgz 2>&1 | grep -q Downloaded && { log "FETCHED"; ls -la $OUT; exit 0; }
  sleep 20
done
log "FETCH FAILED"; exit 1
