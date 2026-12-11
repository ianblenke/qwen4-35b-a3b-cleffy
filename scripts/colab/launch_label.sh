#!/bin/bash
# Phase-1 labelling on one G4: Clef-flash on all records, Clef on the selected share, then the CLINC150 eval rescore.
# Resumes from checkpoints/label/out/ if an earlier session was stopped part-way.
CB=$HOME/.local/bin/colab-headless; S=cleffy1; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/label
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$W"; cd "$W" || exit 1
# staged beforehand: records.part-*, records.gz.sha256, records.sha256 (from build_train.py), eval-v2-clinc150.jsonl
cp "$R"/scripts/colab/label/*.py "$R"/scripts/colab/label/*.sh "$R"/scripts/label.py "$R"/scripts/select_second_teacher.py "$R"/scripts/teacher_eval.py . || exit 1
ls records.part-* records.gz.sha256 records.sha256 eval-v2-clinc150.jsonl >/dev/null || { log "inputs not staged"; exit 1; }
rm -f resume.part-*
if ls "$R"/checkpoints/label/out/*.jsonl >/dev/null 2>&1; then
  tar czf - -C "$R/checkpoints/label" out | split -b 10M -d - resume.part-; log "resuming from $(cat "$R"/checkpoints/label/out/*.jsonl | wc -l) labelled lines"
fi
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy1.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -q "Backend returned HTTP 503" /tmp/cleffy1.out; then
    log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy1.out | cut -c1-300; $CB usage; exit 1
  fi
  log "G4 not allocated (503)"; sleep 30
done
log "allocated"
# backstop: the runtime is kept between runs (the G4 is hard to get), but nothing lives past 24 h from allocation
# even if this script and the supervisor die. A relaunch into an existing session keeps the existing timer.
if ! systemctl --user list-timers --all --no-legend | grep -q "cleffy1-backstop-"; then
  systemd-run --user --unit=cleffy1-backstop-$$ --collect --on-active=24h $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
fi
# a failure before the supervisor takes over keeps the runtime too; the backstop still applies
trap 'log "launcher exited early; runtime kept (stop it with: $CB stop -s $S)"' EXIT
up(){ for t in 1 2 3; do r=$(timeout 600 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
for f in records.part-* resume.part-* records.gz.sha256 records.sha256 eval-v2-clinc150.jsonl setup.sh start.py poll.py go.py label.py select_second_teacher.py teacher_eval.py; do
  [ -e "$f" ] && up $f /content/$f
done
log "uploaded"
timeout 120 $CB exec -s $S -f start.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 60); do
  out=$(timeout 900 $CB exec -s $S -f poll.py --timeout 600 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 30
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
echo "$out" | tail -5
timeout 300 $CB exec -s $S -f go.py --timeout 200 2>&1 | tail -2
log "labelling started; supervisor"
trap - EXIT   # the supervisor owns the shutdown from here (the backstop timer stays armed)
exec python3 "$R/scripts/colab/supervise_label.py"
