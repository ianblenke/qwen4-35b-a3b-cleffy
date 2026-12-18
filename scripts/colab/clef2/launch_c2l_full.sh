#!/bin/bash
# Full Clef-2 labelling of the phase-1 training records on a fresh G4 (session cleffy8): upload, set up, label all 127,041 records, copy home, stop.
# A backstop timer stops the session after 20 h regardless. The pilot (3,000 records) was run separately (launch_c2l_pilot.sh).
CB=$HOME/.local/bin/colab-headless; S=cleffy8; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/label; O=$R/work/clef2; V=$R/scripts/colab/clef2
log(){ echo "$(date '+%F %T') $*"; }
mkdir -p "$O"; cd "$W" || exit 1
ls records.part-* records.gz.sha256 records.sha256 >/dev/null || { log "inputs not staged"; exit 1; }
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/cleffy8.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  if ! grep -q "Backend returned HTTP 503" /tmp/cleffy8.out; then log "STOPPED on an unexpected error:"; tail -8 /tmp/cleffy8.out | cut -c1-300; exit 1; fi
  log "G4 not allocated (503)"; sleep 30
done
log "allocated"; $CB usage | head -3
systemd-run --user --unit=cleffy8-backstop-$$ --collect --on-active=20h $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; $CB stop -s $S; exit 1; }
for f in records.part-*; do up $f /content/$f; done
up records.gz.sha256 /content/records.gz.sha256; up records.sha256 /content/records.sha256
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
# the start must be confirmed: a lost connection leaves the session up, with no run started
started=0
for t in 1 2 3 4 5; do
  timeout 120 $CB exec -s $S -f $V/go_full.py --timeout 100 2>&1 | grep -q STARTED && { started=1; break; }
  log "start attempt $t failed"; sleep 30
done
[ $started = 1 ] || { log "START FAILED, session $S kept"; exit 1; }
log "labelling started"
bad=0
while true; do
  sleep 300
  out=$(timeout 200 $CB exec -s $S -f $V/status_full.py --timeout 150 2>&1)
  echo "$(date +%T) $(echo "$out" | tail -5 | tr '\n' '|' | cut -c1-300)"
  echo "$out" | grep -qE "^RUN-DONE" && { log "full run ended"; echo "$out" | grep -q "^FAILED" && { log "FAILED, session kept"; exit 1; }; break; }
  if echo "$out" | grep -qE "Session .* not found"; then log "SESSION GONE"; exit 2; fi
  if echo "$out" | grep -qE "Connection was lost|Traceback"; then bad=$((bad+1)); [ $bad -ge 6 ] && { log "RUNTIME UNREACHABLE, session kept"; exit 1; }; else bad=0; fi
done
timeout 600 $CB exec -s $S -f $V/pack_full.py --timeout 550 2>&1 | tail -3
timeout 3600 $CB download -s $S /content/full-out.tar $O/full-out.tar 2>&1 | tail -1 && log "results copied: $O/full-out.tar" || { log "DOWNLOAD FAILED, session kept"; exit 1; }
$CB stop -s $S; systemctl --user stop 'cleffy8-backstop-*.timer' 2>/dev/null; log "stopped"; $CB usage | head -3
