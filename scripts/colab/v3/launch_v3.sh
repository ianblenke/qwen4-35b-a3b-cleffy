#!/bin/bash
# Cleffy v3 on a fresh G4 (session cleffy9): stage inputs, allocate, upload, set up, run scripts/colab/v3/v3.sh (data, smoke test,
# training from the published v2 weights with Clef-2 labels), then poll and copy the checkpoint home every 2 hours (a runtime can
# vanish before its nominal 24 h limit). The runtime lasts at most ~24 h after allocation, so a backstop timer stops it at 23.5 h.
CB=$HOME/.local/bin/colab-headless; S=cleffy9; R=$HOME/qwen4-35b-a3b-clef; P=$R/work/p3; W=$R/work/v3; CK=$W/ckpt; V=$R/scripts/colab/v3
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$W" "$CK"; cd "$W" || exit 1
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
if [ ! -f v2w.tgz.sha256 ]; then
  rm -rf v2w-stage && mkdir -p v2w-stage/v2w && cp -r "$E/v2-weights/head" "$E/v2-weights/lora" v2w-stage/v2w/ || exit 1
  tar czf v2w.tgz -C v2w-stage v2w && sha256sum v2w.tgz > v2w.tgz.sha256 && split -b 10M -d -a 3 v2w.tgz v2w.part- || exit 1
fi
mkdir -p cleffy && cp "$R"/cleffy/*.py cleffy/ || exit 1
log "staged: $(ls v2w.part-* | wc -l) weight parts"
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy9.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -qE "Backend returned HTTP 503|ConnectionError|RemoteDisconnected|Connection aborted|Read timed out" /tmp/cleffy9.out; then
    log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy9.out | cut -c1-300; $CB usage; exit 1
  fi
  log "G4 not allocated (503 or a transient connection error)"; sleep 30
done
log "allocated"; $CB usage | head -3
if ! systemctl --user list-timers --all --no-legend | grep -q "cleffy9-backstop-"; then
  systemd-run --user --unit=cleffy9-backstop-$$ --collect --on-active=23h30m $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
fi
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
printf 'import os\nos.makedirs("/content/cleffy", exist_ok=True)\nprint("@@ok")\n' > mkdir_v3.py
timeout 300 $CB exec -s $S -f mkdir_v3.py --timeout 200 2>&1 | grep -q "@@ok" || { log "could not create /content/cleffy"; exit 1; }
for f in records.part-* records.gz.sha256 records.sha256 state.part-* state.tgz.sha256 v2w.part-* v2w.tgz.sha256 ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl \
         eval-v2.sha256 unseen.jsonl; do up $f /content/$f; done
for f in train_head.py unseen_metrics.py teacher_eval.py teacher_eval_img.py build_v2.py mix_v2.py; do up $R/scripts/$f /content/$f; done
up $V/setup_v3.sh /content/setup_v3.sh; up $V/v3.sh /content/v3.sh
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
timeout 120 $CB exec -s $S -f $V/start_v3.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 90); do
  out=$(timeout 300 $CB exec -s $S -f $V/poll_v3.py --timeout 200 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 60
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
log "setup done"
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
