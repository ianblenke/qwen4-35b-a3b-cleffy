#!/bin/bash
# Continuation run on a fresh G4 (session cleffy3, allocated elsewhere): uploads the inputs and the phase-3 weights, sets up,
# starts scripts/colab/head/cont.sh, then polls and copies the checkpoint home every 2 hours (a runtime can vanish before its
# nominal 24 h limit, which is what lost the first attempt).
CB=$HOME/.local/bin/colab-headless; S=cleffy3; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/p3; CK=$W/cont-ckpt
log(){ echo "$(date '+%F %T') $*"; }
cd "$W" || exit 1
mkdir -p $CK; last=$(( $(date +%s) - 7100 ))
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
