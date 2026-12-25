#!/bin/bash
# Queue for a G4, upload the public test sets and scripts, run job.sh, bring the results home. Stops the runtime when all three models are done;
# keeps it (until the 5 h backstop) if one failed, so it can be fixed without queueing again.
CB=$HOME/.local/bin/colab-headless; S=cleffy9; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/v2; O=$R/work/bakeoff; V=$R/scripts/colab/bakeoff
log(){ echo "$(date '+%F %T') $*"; }; mkdir -p $O; n=0
until $CB sessions 2>&1 | grep -q $S; do
  COLAB_CLI_ASSIGN_RETRIES=0 $CB new -s $S --gpu G4 >/tmp/$S.out 2>&1 || true
  $CB sessions 2>&1 | grep -q $S && break
  grep -q "Backend returned HTTP 503" /tmp/$S.out || { log "STOPPED on an unexpected error:"; tail -8 /tmp/$S.out | cut -c1-300; exit 1; }
  n=$((n+1)); [ $((n % 10)) = 1 ] && log "G4 not allocated yet (503, try $n)"; sleep 30
done
log "allocated"; $CB usage | head -3
systemd-run --user --unit=$S-backstop --collect --on-active=5h $CB stop -s $S >/dev/null 2>&1 || { log "no backstop timer"; $CB stop -s $S; exit 1; }
up(){ for t in 1 2 3; do r=$(timeout 900 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; $CB stop -s $S; exit 1; }
for f in ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2.sha256 unseen.jsonl; do up $W/$f /content/$f; done
up $O/sample.jsonl.gz /content/sample.jsonl.gz; for f in eval_http.py job.sh; do up $V/$f /content/$f; done
log "uploaded"; timeout 120 $CB exec -s $S -f $V/start.py --timeout 100 2>&1 | tail -1
exec bash $V/finish.sh
