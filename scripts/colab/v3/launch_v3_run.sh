#!/bin/bash
# Resume the v3 launcher after setup (session cleffy9 already set up): start the run, monitor it, copy the checkpoint home, stop the session.
CB=$HOME/.local/bin/colab-headless; S=cleffy9; R=$HOME/qwen4-35b-a3b-clef; P=$R/work/p3; W=$R/work/v3; CK=$W/ckpt; V=$R/scripts/colab/v3
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$W" "$CK"; cd "$W" || exit 1
started=0
for t in 1 2 3 4 5; do   # a lost connection leaves the session up with no run started: confirm the start
  timeout 120 $CB exec -s $S -f $V/go_v3.py --timeout 100 2>&1 | grep -q STARTED && { started=1; break; }
  log "start attempt $t failed"; sleep 30
done
[ $started = 1 ] || { log "START FAILED, session $S kept"; exit 1; }
log "run started"
last=$(date +%s)
while true; do
  sleep 600
  out=$(timeout 200 $CB exec -s $S -f $V/status_v3.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | grep -E '^step|^===|SMOKE|TRAIN-' | tail -1 | cut -c1-220)"
  echo "$out" | grep -qE "SMOKE-FAILED|TRAIN-FAILED|^FAILED|^RUN-DONE" && { log "run ended"; echo "$out" | tail -6; break; }
  echo "$out" | grep -qE "Session .* not found" && { log "SESSION GONE"; exit 2; }
  if [ $(( $(date +%s) - last )) -gt 7200 ]; then
    timeout 900 $CB exec -s $S -f $V/pack_v3.py --timeout 800 2>&1 | tail -2
    if timeout 3000 $CB download -s $S /content/v3-out.tar $CK/v3-out.tar.new 2>&1 | grep -q Downloaded; then mv -f $CK/v3-out.tar.new $CK/v3-out.tar; log "checkpoint copied"; fi
    last=$(date +%s)
  fi
done
timeout 900 $CB exec -s $S -f $V/pack_v3.py --timeout 800 2>&1 | tail -2
if timeout 3000 $CB download -s $S /content/v3-out.tar $CK/v3-out.tar.new 2>&1 | grep -q Downloaded; then
  mv -f $CK/v3-out.tar.new $CK/v3-out.tar && log "final results copied: $CK/v3-out.tar"
  $CB stop -s $S; systemctl --user stop 'cleffy9-backstop-*.timer' 2>/dev/null; log "stopped"; $CB usage | head -3
else log "FINAL DOWNLOAD FAILED, session $S kept"; exit 1; fi
