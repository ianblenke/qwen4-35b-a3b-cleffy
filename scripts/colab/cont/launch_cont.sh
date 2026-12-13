#!/bin/bash
# Continuation run on a fresh G4 (session cleffy3, allocated elsewhere): uploads the inputs and the phase-3 weights, sets up,
# starts scripts/colab/head/cont.sh, then polls and copies the checkpoint home every 2 hours (a runtime can vanish before its
# nominal 24 h limit, which is what lost the first attempt).
CB=$HOME/.local/bin/colab-headless; S=cleffy3; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/p3; CK=$W/cont-ckpt
log(){ echo "$(date '+%F %T') $*"; }
cd "$W" || exit 1
until $CB sessions 2>&1 | grep -q $S; do sleep 30; done
log "session $S present"
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
printf 'import os\nos.makedirs("/content/cleffy", exist_ok=True)\nprint("@@ok")\n' > mkdir_p3.py
timeout 300 $CB exec -s $S -f mkdir_p3.py --timeout 200 2>&1 | grep -q "@@ok" || { log "could not create /content/cleffy"; exit 1; }
for f in records.part-* records.gz.sha256 records.sha256 state.part-* state.tgz.sha256 ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl \
         eval-v2.sha256 unseen.jsonl train_head.py unseen_metrics.py teacher_eval.py; do up $f /content/$f; done
for f in cont-stage/p3w.part-* cont-stage/p3w.tgz.sha256; do up $f /content/$(basename $f); done
up $R/scripts/colab/cont/setup_cont.sh /content/setup_cont.sh; up $R/scripts/colab/head/cont.sh /content/cont.sh
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
timeout 120 $CB exec -s $S -f $R/scripts/colab/cont/start_cont.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 90); do
  out=$(timeout 300 $CB exec -s $S -f $R/scripts/colab/cont/poll_cont.py --timeout 200 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 60
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
log "setup done"
timeout 120 $CB exec -s $S -f $R/scripts/colab/cont/go_cont.py --timeout 100 2>&1 | tail -2
log "run started"
mkdir -p $CK; last=$(date +%s)
while true; do
  sleep 600
  out=$(timeout 200 $CB exec -s $S -f $R/scripts/colab/cont/status.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | grep -E '^step' | tail -1 | cut -c1-200)"
  echo "$out" | grep -qE "^FAILED|^RUN-DONE" && { log "run ended"; echo "$out" | tail -5; break; }
  echo "$out" | grep -qE "Session .* not found" && { log "SESSION GONE"; break; }
  if [ $(( $(date +%s) - last )) -gt 7200 ]; then
    timeout 900 $CB exec -s $S -f $R/scripts/colab/cont/packckpt.py --timeout 800 2>&1 | tail -2
    if timeout 3000 $CB download -s $S /content/ckpt-out.tar $CK/ckpt-out.tar.new 2>&1 | grep -q Downloaded; then mv -f $CK/ckpt-out.tar.new $CK/ckpt-out.tar; log "checkpoint copied"; fi
    last=$(date +%s)
  fi
done
