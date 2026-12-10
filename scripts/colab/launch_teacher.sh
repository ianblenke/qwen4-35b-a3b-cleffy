#!/bin/bash
# Teacher baseline (Clef-flash, then Clef) on one G4: queue, set up, start, hand to the supervisor.
CB=$HOME/.local/bin/colab-headless; S=cleffy0; R=$HOME/qwen4-35b-a3b-clef; mkdir -p "$R/work/g4"; cd "$R/work/g4"
# stage the remote-side scripts and the eval set (built by scripts/build_eval.py into eval/)
cp "$R"/scripts/colab/remote/* "$R"/scripts/teacher_eval.py . && tar czf eval.tgz eval || { echo "staging failed (is work/g4/eval/ built?)"; exit 1; }
log(){ echo "$(date '+%F %T') $*"; }
# One allocation request about every minute; anything other than a 503 ends the queue.
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy0.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -q "Backend returned HTTP 503" /tmp/cleffy0.out; then
    log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy0.out | cut -c1-300; $CB usage; exit 1
  fi
  log "G4 not allocated (503)"; sleep 30
done
log "allocated"
# backstop: nothing runs past 3 h even if this script and the supervisor die
systemd-run --user --unit=cleffy0-backstop-$$ --collect --on-active=3h $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
trap '$CB stop -s $S; log "runtime stopped"' EXIT
up(){ for t in 1 2 3; do r=$(timeout 600 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
for f in eval.tgz setup.sh start.py poll.py teacher_eval.py go.py; do up $f /content/$f; done
timeout 120 $CB exec -s $S -f start.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 60); do
  out=$(timeout 900 $CB exec -s $S -f poll.py --timeout 600 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -q Traceback && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 30
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
echo "$out" | tail -4
timeout 300 $CB exec -s $S -f go.py --timeout 200 2>&1 | tail -2
log "baseline started; supervisor"
trap - EXIT   # the supervisor owns the shutdown from here (the backstop timer stays armed)
exec python3 "$R/scripts/colab/supervise.py"
