#!/bin/bash
# Follow a running job.sh, bring the results home, and stop the runtime when all three models are done. Also used alone after an ONLY= rerun.
CB=$HOME/.local/bin/colab-headless; S=cleffy9; R=$HOME/qwen4-35b-a3b-clef; O=$R/work/bakeoff; V=$R/scripts/colab/bakeoff
log(){ echo "$(date '+%F %T') $*"; }; bad=0
while true; do
  sleep 90; out=$(timeout 200 $CB exec -s $S -f $V/status.py --timeout 150 2>&1); echo "$(date +%T) $(echo "$out" | tail -9 | tr '\n' '|' | cut -c1-900)"
  echo "$out" | grep -q "RUN-DONE" && break
  if echo "$out" | grep -qE "Session .* not found"; then bad=$((bad+1)); [ $bad -ge 3 ] && { log "SESSION GONE"; exit 2; }; else bad=0; fi
done
timeout 300 $CB exec -s $S -f $V/pack.py --timeout 250 2>&1 | tail -2; timeout 1800 $CB download -s $S /content/out.tar $O/out.tar 2>&1 | tail -1
tar tf $O/out.tar >/dev/null && log "results copied" || { log "DOWNLOAD FAILED, runtime kept"; exit 3; }
if echo "$out" | grep -q "RUN-DONE 3 of 3"; then $CB stop -s $S; systemctl --user stop $S-backstop.timer 2>/dev/null; log "stopped"; else log "NOT ALL DONE: runtime kept"; fi; $CB usage | head -3
