#!/bin/bash
# Clef-2 labelling pilot on a fresh G4 (session cleffy7): 3,000 stratified phase-1 records (public sources only), results copied home.
# The session is KEPT afterwards for the full run (go_full.py); a backstop timer stops it after 20 h regardless.
CB=$HOME/.local/bin/colab-headless; S=cleffy7; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/label; O=$R/work/clef2; V=$R/scripts/colab/clef2
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$O"; cd "$W" || exit 1
ls records.part-* records.gz.sha256 records.sha256 "$O/pilot-ids.txt" >/dev/null || { log "inputs not staged"; exit 1; }
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy7.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -q "Backend returned HTTP 503" /tmp/cleffy7.out; then log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy7.out | cut -c1-300; exit 1; fi
  log "G4 not allocated (503)"; sleep 30
done
log "allocated"; $CB usage | head -3
systemd-run --user --unit=cleffy7-backstop-$$ --collect --on-active=20h $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; $CB stop -s $S; exit 1; }
for f in records.part-*; do up $f /content/$f; done
up records.gz.sha256 /content/records.gz.sha256; up records.sha256 /content/records.sha256; up $O/pilot-ids.txt /content/pilot-ids.txt
up $R/scripts/label.py /content/label.py
up $V/setup_c2l.sh /content/setup_c2l.sh
log "uploaded"
timeout 120 $CB exec -s $S -f $V/start_c2l.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 180); do
  out=$(timeout 300 $CB exec -s $S -f $V/poll_c2l.py --timeout 200 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED" && { log "SETUP FAILED"; echo "$out" | tail -15; $CB stop -s $S; exit 1; }
  sleep 60
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; $CB stop -s $S; exit 1; }
log "setup done"
timeout 120 $CB exec -s $S -f $V/go_pilot.py --timeout 100 2>&1 | tail -2
while true; do
  sleep 120
  out=$(timeout 200 $CB exec -s $S -f $V/status_c2l.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | tail -5 | tr '\n' '|' | cut -c1-300)"
  echo "$out" | grep -qE "^RUN-DONE" && { log "pilot ended"; break; }
  echo "$out" | grep -qE "Session .* not found" && { log "SESSION GONE"; exit 2; }
done
timeout 300 $CB exec -s $S -f $V/pack_pilot.py --timeout 250 2>&1 | tail -2
timeout 1800 $CB download -s $S /content/pilot-out.tar $O/pilot-out.tar 2>&1 | tail -1 && log "pilot copied: $O/pilot-out.tar"
log "session $S kept for the full run"; $CB usage | head -3
