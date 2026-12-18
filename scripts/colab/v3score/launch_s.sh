#!/bin/bash
# Score the trained Cleffy v3 weights on the full evaluation sets with probabilities saved (no training), on a fresh G4 (session cleffy10).
# Inputs are the ones staged for training in work/v3, plus the v3 weights. Results: work/v3score/score-out.tar. The session is stopped afterwards;
# a backstop timer stops it after 6 h regardless.
CB=$HOME/.local/bin/colab-headless; S=cleffy10; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/v3; O=$R/work/v3score; V=$R/scripts/colab/v3score
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$W" "$O"; cd "$W" || exit 1
# inputs: the phase-1 records (same file the labels were made for), the evaluation sets from v2, the Clef-2 labels as state, the v2 weights
L=$R/work/label; E=$R/work/v2; C2=$R/work/clef2/full/out/clef2.jsonl
for f in $(cd "$L" && ls records.part-*) records.gz.sha256 records.sha256; do [ -e "$f" ] || cp "$L/$f" . || { log "missing $L/$f"; exit 1; }; done
for f in ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2.sha256; do [ -e "$f" ] || cp "$E/$f" . || { log "missing $E/$f"; exit 1; }; done
[ -e unseen.jsonl ] || cp "$R/work/p3/unseen.jsonl" . || exit 1
if [ ! -f state.tgz.sha256 ]; then   # Clef-2 labels in the clef-flash slot (train_head.py and build_v2.py read out/clef-flash.jsonl and out/clef.jsonl; clef.jsonl is left out)
  [ -s "$C2" ] || { log "missing $C2"; exit 1; }
  rm -rf state-stage && mkdir -p state-stage/out && cp "$C2" state-stage/out/clef-flash.jsonl || exit 1
  tar czf state.tgz -C state-stage out && sha256sum state.tgz > state.tgz.sha256 && split -b 10M -d -a 3 state.tgz state.part- || exit 1
fi
if [ ! -f v3w.tgz.sha256 ]; then
  rm -rf v3w-stage && mkdir -p v3w-stage/v3w && cp -r "$R/work/v3/out/v3-run/head" "$R/work/v3/out/v3-run/lora" v3w-stage/v3w/ || exit 1
  tar czf v3w.tgz -C v3w-stage v3w && sha256sum v3w.tgz > v3w.tgz.sha256 && split -b 10M -d -a 3 v3w.tgz v3w.part- || exit 1
fi
mkdir -p cleffy && cp "$R"/cleffy/*.py cleffy/ || exit 1
log "staged: $(ls v3w.part-* | wc -l) weight parts"
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy10.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -qE "Backend returned HTTP 503|ConnectionError|RemoteDisconnected|Connection aborted|Read timed out" /tmp/cleffy10.out; then
    log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy10.out | cut -c1-300; $CB usage; exit 1
  fi
  log "G4 not allocated (503 or a transient connection error)"; sleep 30
done
log "allocated"; $CB usage | head -3
if ! systemctl --user list-timers --all --no-legend | grep -q "cleffy10-backstop-"; then
  systemd-run --user --unit=cleffy10-backstop-$$ --collect --on-active=6h $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
fi
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
printf 'import os\nos.makedirs("/content/cleffy", exist_ok=True)\nprint("@@ok")\n' > mkdir_v3.py
timeout 300 $CB exec -s $S -f mkdir_v3.py --timeout 200 2>&1 | grep -q "@@ok" || { log "could not create /content/cleffy"; exit 1; }
for f in records.part-* records.gz.sha256 records.sha256 state.part-* state.tgz.sha256 v3w.part-* v3w.tgz.sha256 ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl \
         eval-v2.sha256 unseen.jsonl; do up $f /content/$f; done
for f in train_head.py unseen_metrics.py teacher_eval.py teacher_eval_img.py build_v2.py mix_v2.py; do up $R/scripts/$f /content/$f; done
up $V/setup_s.sh /content/setup_s.sh; up $V/score_s.sh /content/score_s.sh
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
log "uploaded"
timeout 120 $CB exec -s $S -f $V/start_s.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 120); do
  out=$(timeout 300 $CB exec -s $S -f $V/poll_s.py --timeout 200 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  # a lost connection in the poll call itself is not a setup failure; only the setup log's own failure lines are
  echo "$out" | grep -q "Connection was lost" || { echo "$out" | grep -qE "^Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }; }
  sleep 60
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout, session $S kept"; exit 1; }
log "setup done"
started=0
for t in 1 2 3 4 5; do
  timeout 120 $CB exec -s $S -f $V/go_s.py --timeout 100 2>&1 | grep -q STARTED && { started=1; break; }
  log "start attempt $t failed"; sleep 30
done
[ $started = 1 ] || { log "START FAILED, session $S kept"; exit 1; }
log "scoring started"
bad=0
while true; do
  sleep 240
  out=$(timeout 200 $CB exec -s $S -f $V/status_s.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | tail -5 | tr '\n' '|' | cut -c1-300)"
  echo "$out" | grep -qE "^RUN-DONE" && { log "scoring ended"; echo "$out" | grep -q "^FAILED" && { log "FAILED, session kept"; exit 1; }; break; }
  if echo "$out" | grep -qE "Session .* not found"; then log "SESSION GONE"; exit 2; fi
  if echo "$out" | grep -qE "Connection was lost"; then bad=$((bad+1)); [ $bad -ge 8 ] && { log "RUNTIME UNREACHABLE, session kept"; exit 1; }; else bad=0; fi
done
timeout 600 $CB exec -s $S -f $V/pack_s.py --timeout 550 2>&1 | tail -3
if timeout 3000 $CB download -s $S /content/score-out.tar $O/score-out.tar 2>&1 | grep -q Downloaded; then
  log "results copied: $O/score-out.tar"
  $CB stop -s $S; systemctl --user stop 'cleffy10-backstop-*.timer' 2>/dev/null; log "stopped"; $CB usage | head -3
else log "DOWNLOAD FAILED, session $S kept"; exit 1; fi
