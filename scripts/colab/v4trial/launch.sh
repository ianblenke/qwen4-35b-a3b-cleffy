#!/bin/bash
# v4 trial: queue for a G4, upload, run job.sh, bring everything home, stop the runtime. Runs as an enabled systemd user unit and keeps its place in
# $O/state, so it carries on after a reboot. The stop timer is a real unit file with an absolute time (Persistent), so it also survives one.
CB=${CB:-$HOME/.local/bin/colab-headless}; S=cleffy11; R=$HOME/qwen4-35b-a3b-clef; O=${O:-$R/work/v4/run}; V=$R/scripts/colab/v4trial; U=$HOME/.config/systemd/user; HOURS=${HOURS:-7.3}
mkdir -p $O/state $O/up; cd $O; log(){ echo "$(date '+%F %T') $*"; }; st(){ [ -f state/$1 ]; }; mark(){ date > state/$1; }
off(){ $CB stop -s $S; systemctl --user disable --now cleffy11-stop.timer >/dev/null 2>&1; systemctl --user disable cleffy11.service >/dev/null 2>&1; rm -f $U/cleffy11-stop.timer $U/cleffy11-stop.service; $CB usage | head -3; }
st finished && { log "already finished"; exit 0; }
if ! st staged; then
  rm -rf up/*; mkdir -p up/data; cp $R/work/v4/trial/{mix,broad-heldout,index,labels-replay}.jsonl $R/work/v2/{unseen,ag_news,banking77,clinc150,emotion}.jsonl $R/work/v2/eval-v2.sha256 up/data/ || exit 1
  tar czf up/data.tgz -C up data && ( cd up && sha256sum data.tgz > data.sha256 && split -b 10M -d -a 3 data.tgz data.part- ) && cp $R/work/v3/v3w.part-* $R/work/v3/v3w.tgz.sha256 up/ || exit 1
  cp $R/scripts/{train_head,score_sets,unseen_metrics,teacher_eval}.py $V/job.sh $V/label_http.py $R/scripts/colab/bakeoff/eval_http.py up/ && for f in $R/cleffy/*.py; do cp $f up/cleffy__$(basename $f); done; rm -rf up/data up/data.tgz; mark staged; log "staged $(ls up | wc -l) files, $(du -sh up | cut -f1)"
fi
n=0; while ! st allocated; do
  $CB sessions 2>&1 | grep -q $S || COLAB_CLI_ASSIGN_RETRIES=0 timeout 300 $CB new -s $S --gpu G4 > new.out 2>&1
  if $CB sessions 2>&1 | grep -q $S; then
    at=$(date -d "+$(python3 -c "print(int($HOURS*60))") minutes" '+%F %T'); mkdir -p $U
    printf '[Service]\nType=oneshot\nExecStart=%s stop -s %s\n' $CB $S > $U/cleffy11-stop.service; printf '[Timer]\nOnCalendar=%s\nPersistent=true\nAccuracySec=10s\n[Install]\nWantedBy=timers.target\n' "$at" > $U/cleffy11-stop.timer
    systemctl --user daemon-reload; systemctl --user enable --now cleffy11-stop.timer >/dev/null 2>&1 || { log "no stop timer"; off; exit 1; }
    mark allocated; log "allocated; hard stop at $at"; $CB usage | head -3; break
  fi
  grep -qE "Backend returned HTTP 503|ConnectionError|RemoteDisconnected|Connection aborted|Read timed out|NameResolution|Max retries" new.out || { log "STOPPED on an unexpected error:"; tail -8 new.out | cut -c1-300; exit 1; }
  n=$((n+1)); [ $((n % 20)) = 1 ] && log "G4 not allocated yet (try $n)"; sleep 30
done
$CB sessions 2>&1 | grep -q $S || { log "SESSION GONE"; exit 2; }
if ! st uploaded; then
  up(){ for t in 1 2 3 4; do r=$(timeout 900 $CB upload -s $S "$1" "/content/$(basename $1)" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "UPLOAD FAILED $1: $(echo "$r" | tail -2 | cut -c1-300)"; return 1; }
  for f in up/*; do st "up-$(basename $f)" && continue; up $f || { off; exit 1; }; mark "up-$(basename $f)"; done; rm -f state/up-*; mark uploaded; log "uploaded"
fi
st started || { timeout 120 $CB exec -s $S -f $V/start.py --timeout 100 2>&1 | tee start.out | tail -2; grep -q STARTED start.out || { log "START FAILED"; exit 1; }; mark started; }
bad=0; while true; do
  sleep ${POLL:-100}; out=$(timeout 200 $CB exec -s $S -f $V/status.py --timeout 150 2>&1); echo "$(date +%T) $(echo "$out" | grep -v '^$' | tail -11 | tr '\n' '|' | cut -c1-1500)"
  echo "$out" | grep -q "RUN-DONE" && break
  if echo "$out" | grep -qE "Session .* not found"; then bad=$((bad+1)); [ $bad -ge 3 ] && { log "SESSION GONE"; exit 2; }; else bad=0; fi
done
get(){ for t in 1 2 3; do timeout 1500 $CB download -s $S /content/$1 $O/$1 2>&1 | grep -q Downloaded && return 0; sleep 10; done; log "DOWNLOAD FAILED $1"; return 1; }
timeout 600 $CB exec -s $S -f $V/pack.py --timeout 550 2>&1 | tee pack.out | tail -8
get results.tgz && tar tzf results.tgz >/dev/null && log "results copied" || exit 3
if echo "$out" | grep -q "RUN-DONE ok"; then for a in A B; do get weights-$a.tar; done; grep -E "results.tgz|weights-.*tar" pack.out | grep -E "^[0-9a-f]{64}" | sha256sum -c -; mark finished; off; log "ALL DONE, card stopped"
else log "JOB FAILED, card kept 40 minutes for a fix"; systemd-run --user --unit=cleffy11-failstop --collect --on-active=40min $CB stop -s $S >/dev/null 2>&1; fi
