#!/bin/bash
# Unattended hand-over from the labelling runs to phase 2 in the kept cleffy1 runtime:
# wait for the running labelling pass to end and be fetched, then replace the labelling supervisor (its 24 h cap
# counts from the first allocation) with a fresh one, re-arm the 24 h backstop from now, and launch phase 2.
R=$HOME/qwen4-35b-a3b-clef; CB=$HOME/.local/bin/colab-headless; S=cleffy1
log(){ echo "$(date '+%F %T') $*"; }
until [ -f "$R/checkpoints/label/RUN-ENDED" ]; do
  systemctl --user is-active -q cleffy1-launch || { log "labelling supervisor gone before the run ended"; exit 1; }
  sleep 60
done
why=$(cat "$R/checkpoints/label/RUN-ENDED"); log "labelling run ended: $why"
[ "$why" = finished ] || { log "not starting phase 2 after a failed labelling run"; exit 1; }
n=$(wc -l < "$R/checkpoints/label/out/clef.jsonl"); want=$(wc -l < "$R/checkpoints/label/out/clef-ids-2.txt")
[ "$n" = "$want" ] || { log "clef.jsonl has $n lines, expected $want"; exit 1; }
systemctl --user stop cleffy1-launch; log "labelling supervisor stopped (runtime kept)"
for t in $(systemctl --user list-timers --all --no-legend | grep -o "cleffy1-backstop-[0-9a-z-]*\.timer"); do
  systemctl --user stop "$t"; log "old backstop $t stopped"
done
systemd-run --user --unit=cleffy1-backstop-p2 --collect --on-active=24h $CB stop -s $S >/dev/null || { log "no backstop"; exit 1; }
log "backstop re-armed for 24 h"
systemd-run --user --unit=cleffy1-sup2 --collect -E CAP_H=24 -E KEEP=1 \
  /bin/bash -c "exec python3 $R/scripts/colab/supervise_label.py >> $R/logs/head-supervise.log 2>&1" >/dev/null || { log "supervisor did not start"; exit 1; }
sleep 30
SUP=cleffy1-sup2 bash "$R/scripts/colab/launch_head.sh"
