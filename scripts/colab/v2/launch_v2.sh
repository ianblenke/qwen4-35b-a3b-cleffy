#!/bin/bash
# Cleffy v2 on a fresh G4 (session cleffy5): stage inputs, allocate, upload, set up, run scripts/colab/v2/v2.sh (data, smoke test,
# training from the phase-3b weights, teacher reference scores), then poll and copy the checkpoint home every 2 hours (a runtime can
# vanish before its nominal 24 h limit). The runtime lasts at most ~24 h after allocation, so a backstop timer stops it at 23.5 h.
CB=$HOME/.local/bin/colab-headless; S=cleffy5; R=$HOME/qwen4-35b-a3b-clef; P=$R/work/p3; W=$R/work/v2; CK=$W/ckpt; V=$R/scripts/colab/v2
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$W" "$CK"; cd "$W" || exit 1
for f in $(cd "$P" && ls records.part-* state.part-*) records.gz.sha256 records.sha256 state.tgz.sha256 ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2.sha256 unseen.jsonl; do
  [ -e "$f" ] || cp "$P/$f" . || { log "missing $P/$f"; exit 1; }
done
if [ ! -f p3b.tgz.sha256 ]; then
  rm -rf p3b-stage && mkdir -p p3b-stage/p3b && cp -r "$P/phase3b-weights/head" "$P/phase3b-weights/lora" p3b-stage/p3b/ || exit 1
  tar czf p3b.tgz -C p3b-stage p3b && sha256sum p3b.tgz > p3b.tgz.sha256 && split -b 10M -d -a 3 p3b.tgz p3b.part- || exit 1
fi
mkdir -p cleffy && cp "$R"/cleffy/*.py cleffy/ || exit 1
log "staged: $(ls p3b.part-* | wc -l) weight parts"
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy5.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -q "Backend returned HTTP 503" /tmp/cleffy5.out; then
    log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy5.out | cut -c1-300; $CB usage; exit 1
  fi
  log "G4 not allocated (503)"; sleep 30
done
log "allocated"; $CB usage | head -3
if ! systemctl --user list-timers --all --no-legend | grep -q "cleffy5-backstop-"; then
  systemd-run --user --unit=cleffy5-backstop-$$ --collect --on-active=23h30m $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
fi
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
printf 'import os\nos.makedirs("/content/cleffy", exist_ok=True)\nprint("@@ok")\n' > mkdir_v2.py
timeout 300 $CB exec -s $S -f mkdir_v2.py --timeout 200 2>&1 | grep -q "@@ok" || { log "could not create /content/cleffy"; exit 1; }
for f in records.part-* records.gz.sha256 records.sha256 state.part-* state.tgz.sha256 p3b.part-* p3b.tgz.sha256 ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl \
         eval-v2.sha256 unseen.jsonl; do up $f /content/$f; done
for f in train_head.py unseen_metrics.py teacher_eval.py teacher_eval_img.py build_v2.py mix_v2.py; do up $R/scripts/$f /content/$f; done
up $V/setup_v2.sh /content/setup_v2.sh; up $V/v2.sh /content/v2.sh
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
timeout 120 $CB exec -s $S -f $V/start_v2.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 90); do
  out=$(timeout 300 $CB exec -s $S -f $V/poll_v2.py --timeout 200 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 60
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
log "setup done"
timeout 120 $CB exec -s $S -f $V/go_v2.py --timeout 100 2>&1 | tail -2
log "run started"
last=$(date +%s)
while true; do
  sleep 600
  out=$(timeout 200 $CB exec -s $S -f $V/status_v2.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | grep -E '^step|^===|SMOKE|TRAIN-' | tail -1 | cut -c1-220)"
  echo "$out" | grep -qE "SMOKE-FAILED|TRAIN-FAILED|^FAILED|^RUN-DONE" && { log "run ended"; echo "$out" | tail -6; break; }
  echo "$out" | grep -qE "Session .* not found" && { log "SESSION GONE"; exit 2; }
  if [ $(( $(date +%s) - last )) -gt 7200 ]; then
    timeout 900 $CB exec -s $S -f $V/pack_v2.py --timeout 800 2>&1 | tail -2
    if timeout 3000 $CB download -s $S /content/v2-out.tar $CK/v2-out.tar.new 2>&1 | grep -q Downloaded; then mv -f $CK/v2-out.tar.new $CK/v2-out.tar; log "checkpoint copied"; fi
    last=$(date +%s)
  fi
done
timeout 900 $CB exec -s $S -f $V/pack_v2.py --timeout 800 2>&1 | tail -2
timeout 3000 $CB download -s $S /content/v2-out.tar $CK/v2-out.tar.new 2>&1 | grep -q Downloaded && mv -f $CK/v2-out.tar.new $CK/v2-out.tar && log "final results copied: $CK/v2-out.tar"
log "done; runtime $S left allocated (backstop stops it)"
