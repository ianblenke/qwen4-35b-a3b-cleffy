#!/bin/bash
# Clef-2 comparison on a fresh G4 (session cleffy6): upload the evaluation sets and scripts, download Cloudflare/clef-2 on the runtime,
# score text, unseen and image sets, copy the results home, then stop the runtime. A backstop timer stops it after 8 h regardless.
CB=$HOME/.local/bin/colab-headless; S=cleffy6; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/v2; O=$R/work/clef2; V=$R/scripts/colab/clef2
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$O"; cd "$W" || exit 1
for f in ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2.sha256 unseen.jsonl; do [ -e "$f" ] || { log "missing $f"; exit 1; }; done
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy6.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -q "Backend returned HTTP 503" /tmp/cleffy6.out; then log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy6.out | cut -c1-300; exit 1; fi
  log "G4 not allocated (503)"; sleep 30
done
log "allocated"; $CB usage | head -3
systemd-run --user --unit=cleffy6-backstop-$$ --collect --on-active=8h $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; $CB stop -s $S; exit 1; }
for f in ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2.sha256 unseen.jsonl; do up $f /content/$f; done
for f in teacher_eval.py teacher_eval_img.py label.py score_labels.py unseen_metrics.py build_v2.py; do up $R/scripts/$f /content/$f; done
up $V/setup_c2.sh /content/setup_c2.sh; up $V/c2.sh /content/c2.sh
log "uploaded"
timeout 120 $CB exec -s $S -f $V/start_c2.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 180); do
  out=$(timeout 300 $CB exec -s $S -f $V/poll_c2.py --timeout 200 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; $CB stop -s $S; exit 1; }
  sleep 60
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; $CB stop -s $S; exit 1; }
log "setup done"
timeout 120 $CB exec -s $S -f $V/go_c2.py --timeout 100 2>&1 | tail -2
while true; do
  sleep 300
  out=$(timeout 200 $CB exec -s $S -f $V/status_c2.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | tail -4 | tr '\n' '|' | cut -c1-260)"
  echo "$out" | grep -qE "^RUN-DONE|^FAILED" && { log "run ended"; break; }
  echo "$out" | grep -qE "Session .* not found" && { log "SESSION GONE"; exit 2; }
done
timeout 300 $CB exec -s $S -f $V/pack_c2.py --timeout 250 2>&1 | tail -2
timeout 1800 $CB download -s $S /content/c2-out.tar $O/c2-out.tar 2>&1 | tail -1 && log "results copied: $O/c2-out.tar"
$CB stop -s $S; systemctl --user stop 'cleffy6-backstop-*.timer' 2>/dev/null; log "stopped"; $CB usage | head -3
