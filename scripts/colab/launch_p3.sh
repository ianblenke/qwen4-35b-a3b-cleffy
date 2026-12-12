#!/bin/bash
# Phase-3 preparation on a fresh G4 (session cleffy2): both teachers and the phase-2 head on the unseen set, then the
# rank-64 and rank-256 pilots. Everything the runtime needs is uploaded from home: records, labels, the phase-2 head,
# eval sets and code. The runtime lasts at most ~24 h after allocation (Colab's limit), so the supervisor caps at 23 h
# and a backstop timer stops it then.
CB=$HOME/.local/bin/colab-headless; S=cleffy2; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/p3
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$W"; cd "$W" || exit 1
L=$R/work/label; H=$R/work/head; C=$R/checkpoints/label
cp "$L"/records.part-* "$L"/records.gz.sha256 "$L"/records.sha256 . || exit 1
cp "$H"/ag_news.jsonl "$H"/banking77.jsonl "$H"/clinc150.jsonl "$H"/emotion.jsonl "$H"/eval-v2.sha256 "$H"/unseen.jsonl . || exit 1
cp "$R"/scripts/colab/head/pilots.sh "$R"/scripts/colab/head/go_pilots.py "$R"/scripts/colab/p3/*.py "$R"/scripts/colab/p3/*.sh \
   "$R"/scripts/train_head.py "$R"/scripts/unseen_metrics.py "$R"/scripts/score_labels.py "$R"/scripts/teacher_eval.py "$R"/scripts/label.py . || exit 1
mkdir -p cleffy && cp "$R"/cleffy/*.py cleffy/ || exit 1
# labels and the phase-2 head travel as one archive in 10 MB parts
rm -f state.part-* state.tgz
tar czf state.tgz -C "$C" out/clef-flash.jsonl out/clef.jsonl out/p2/head || exit 1
sha256sum state.tgz > state.tgz.sha256 && split -b 10M -d -a 3 state.tgz state.part- || exit 1
log "staged $(ls state.part-* | wc -l) state parts"
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy2.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -q "Backend returned HTTP 503" /tmp/cleffy2.out; then
    log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy2.out | cut -c1-300; $CB usage; exit 1
  fi
  log "G4 not allocated (503)"; sleep 30
done
log "allocated"
if ! systemctl --user list-timers --all --no-legend | grep -q "cleffy2-backstop-"; then
  systemd-run --user --unit=cleffy2-backstop-$$ --collect --on-active=23h30m $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
fi
trap 'log "launcher exited early; runtime kept (stop it with: $CB stop -s $S)"' EXIT
up(){ for t in 1 2 3; do r=$(timeout 600 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
printf 'import os\nos.makedirs("/content/cleffy", exist_ok=True)\nprint("@@ok")\n' > mkdir_p3.py
timeout 300 $CB exec -s $S -f mkdir_p3.py --timeout 200 2>&1 | grep -q "@@ok" || { log "could not create /content/cleffy"; exit 1; }
for f in records.part-* records.gz.sha256 records.sha256 state.part-* state.tgz.sha256 ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl \
         eval-v2.sha256 unseen.jsonl setup_p3.sh start_p3.py poll_p3.py pilots.sh go_pilots.py train_head.py unseen_metrics.py \
         score_labels.py teacher_eval.py label.py; do up $f /content/$f; done
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
timeout 120 $CB exec -s $S -f start_p3.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 60); do
  out=$(timeout 900 $CB exec -s $S -f poll_p3.py --timeout 600 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 30
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
echo "$out" | tail -6
if [ -n "$PILOT_EPOCHS" ]; then
  python3 -c 'import os; print("import os\nos.environ[\"PILOT_EPOCHS\"] = " + repr(os.environ["PILOT_EPOCHS"]))' > go_pilots_env.py
  cat go_pilots.py >> go_pilots_env.py; GO=go_pilots_env.py
else GO=go_pilots.py; fi
timeout 300 $CB exec -s $S -f $GO --timeout 200 2>&1 | tail -2
log "pilots started; supervisor"
trap - EXIT
SESSION=$S WORK_DIR=work/p3 OUT_DIR=checkpoints/p3 CAP_H=23 exec python3 "$R/scripts/colab/supervise_label.py"
