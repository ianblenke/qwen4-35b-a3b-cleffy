#!/bin/bash
# v4 trial: queue for a G4, upload, run job.sh, bring everything home, stop the runtime. Runs as an enabled systemd user unit and keeps its place in
# $O/state, so it carries on after a reboot. The stop timer is a real unit file with an absolute time (Persistent), so it also survives one.
CB=${CB:-$HOME/.local/bin/colab-headless}; S=${S:-cleffy11}; STAGE=${STAGE:-stage_trial.sh}; WEIGHTS=${WEIGHTS-A B}; R=$HOME/qwen4-35b-a3b-clef; O=${O:-$R/work/v4/run}; V=$R/scripts/colab/v4trial; U=$HOME/.config/systemd/user; HOURS=${HOURS:-7.3}
mkdir -p $O/state $O/up; cd $O; log(){ echo "$(date '+%F %T') $*"; }; st(){ [ -f state/$1 ]; }; mark(){ date > state/$1; }
off(){ $CB stop -s $S; systemctl --user disable --now $S-stop.timer >/dev/null 2>&1; systemctl --user disable $S.service >/dev/null 2>&1; rm -f $U/$S-stop.timer $U/$S-stop.service; $CB usage | head -3; }
# the internet can come back long after this machine does; until then the Colab tool cannot renew its login and asks for a new sign-in, which looks like a real error
net(){ curl -s -o /dev/null -m 10 https://oauth2.googleapis.com/; }; wnet(){ net && return; log "waiting for the internet"; until net; do sleep ${RETRY:-30}; done; log "internet is back"; }
st finished && { log "already finished"; exit 0; }
if ! st staged; then rm -rf up/*; . $V/$STAGE || { log "staging failed"; exit 1; }; mark staged; log "staged $(ls up | wc -l) files, $(du -sh up | cut -f1)"; fi
n=0; while ! st allocated; do wnet
  $CB sessions 2>&1 | grep -q $S || COLAB_CLI_ASSIGN_RETRIES=0 timeout 300 $CB new -s $S --gpu G4 > new.out 2>&1
  if $CB sessions 2>&1 | grep -q $S; then
    at=$(date -d "+$(python3 -c "print(int($HOURS*60))") minutes" '+%F %T'); mkdir -p $U
    printf '[Service]\nType=oneshot\nExecStart=%s stop -s %s\n' $CB $S > $U/$S-stop.service; printf '[Timer]\nOnCalendar=%s\nPersistent=true\nAccuracySec=10s\n[Install]\nWantedBy=timers.target\n' "$at" > $U/$S-stop.timer
    systemctl --user daemon-reload; systemctl --user enable --now $S-stop.timer >/dev/null 2>&1 || { log "no stop timer"; off; exit 1; }
    mark allocated; log "allocated; hard stop at $at"; $CB usage | head -3; break
  fi
  grep -qE "Backend returned HTTP 503|ConnectionError|RemoteDisconnected|Connection aborted|Read timed out|NameResolution|Max retries" new.out || ! net || { log "STOPPED on an unexpected error:"; tail -8 new.out | cut -c1-300; exit 1; }
  n=$((n+1)); [ $((n % 20)) = 1 ] && log "G4 not allocated yet (try $n)"; sleep 30
done
there(){ for t in $(seq 60); do wnet; r=$(timeout 90 $CB sessions 2>&1); echo "$r" | grep -q $S && return 0; echo "$r" | grep -q "No active sessions found" && return 1; [ $t = 1 ] && log "no answer about the session yet (network not up?)"; sleep ${RETRY:-30}; done; return 1; }
there || { log "SESSION GONE"; exit 2; }   # after a power cut this can run before the network is up, which is not the same as a lost session
if ! st uploaded; then
  up(){ for t in 1 2 3 4; do wnet; r=$(timeout 900 $CB upload -s $S "$1" "/content/$(basename $1)" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "UPLOAD FAILED $1: $(echo "$r" | tail -2 | cut -c1-300)"; return 1; }
  for f in up/*; do st "up-$(basename $f)" && continue; up $f || { off; exit 1; }; mark "up-$(basename $f)"; done; rm -f state/up-*; mark uploaded; log "uploaded"
fi
sed "s/7\.6 \* 3600/$(python3 -c "print($HOURS + .3)") * 3600/" $V/start.py > start-run.py   # the runtime's own stop comes 18 minutes after the timer here
st started || { wnet; timeout 120 $CB exec -s $S -f start-run.py --timeout 100 2>&1 | tee start.out | tail -2; grep -q STARTED start.out || { log "START FAILED"; exit 1; }; mark started; }
bad=0; saved=$(date +%s); while true; do
  sleep ${POLL:-100}; out=$(timeout 200 $CB exec -s $S -f $V/status.py --timeout 150 2>&1); echo "$(date +%T) $(echo "$out" | grep -v '^$' | tail -11 | tr '\n' '|' | cut -c1-1500)"
  echo "$out" | grep -q "RUN-DONE" && break
  if [ -n "$CKPT_HOURS" ] && [ $(( $(date +%s) - saved )) -gt $((CKPT_HOURS * 3600)) ] && ! echo "$out" | grep -q "train ok"; then   # a runtime can vanish: keep a recent checkpoint here
    saved=$(date +%s); mkdir -p ckpt; h=$(timeout 600 $CB exec -s $S -f $V/pack_ckpt.py --timeout 550 2>&1 | grep -oE "^[0-9a-f]{64}")
    if [ -n "$h" ] && timeout 3000 $CB download -s $S /content/ckpt-out.tar $O/ckpt/new.tar 2>&1 | grep -q Downloaded && echo "$h  ckpt/new.tar" | sha256sum -c --quiet -; then mv -f ckpt/new.tar ckpt/ckpt-out.tar; log "checkpoint copied"; else log "no checkpoint copied this time"; fi
  fi
  if echo "$out" | grep -qE "Session .* not found"; then bad=$((bad+1)); [ $bad -ge 3 ] && { log "SESSION GONE"; exit 2; }; else bad=0; fi
done; wnet
get(){ for t in 1 2 3; do wnet; timeout 1500 $CB download -s $S /content/$1 $O/$1 2>&1 | grep -q Downloaded && return 0; sleep 10; done; log "DOWNLOAD FAILED $1"; return 1; }
timeout 600 $CB exec -s $S -f $V/pack.py --timeout 550 2>&1 | tee pack.out | tail -8
get results.tgz && tar tzf results.tgz >/dev/null && log "results copied" || exit 3
if echo "$out" | grep -q "RUN-DONE ok"; then for a in $WEIGHTS; do get weights-$a.tar && grep -E "^[0-9a-f]{64} +weights-$a.tar" pack.out | sha256sum -c - || { log "weights $a not here yet, card kept"; exit 3; }; done; mark finished; off; log "ALL DONE, card stopped"
else log "JOB FAILED, card kept 40 minutes for a fix"; systemd-run --user --unit=$S-failstop --collect --on-active=40min $CB stop -s $S >/dev/null 2>&1; fi
