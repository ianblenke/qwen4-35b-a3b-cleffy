#!/bin/bash
# Phase 2 (head on frozen Qwen4) in the kept labelling runtime (session cleffy1). Needs that runtime: it holds
# records.jsonl and the teacher labels. The labelling supervisor (unit cleffy1-launch) keeps watching label.log and
# run.log, brings /content/out home every 30 min and keeps the runtime when the run ends.
# HEAD_ARGS overrides the training arguments (see scripts/colab/head/go_head.py for the defaults).
CB=$HOME/.local/bin/colab-headless; S=cleffy1; R=$HOME/qwen4-35b-a3b-clef; W=$R/work/head
log(){ echo "$(date '+%F %T') $*"; }
cd "$W" || exit 1
# staged beforehand: ag_news/banking77/clinc150/emotion.jsonl from eval-v2, eval-v2.sha256
ls ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2.sha256 >/dev/null || { log "inputs not staged"; exit 1; }
cp "$R"/scripts/colab/head/*.py "$R"/scripts/colab/head/*.sh "$R"/scripts/train_head.py "$R"/scripts/teacher_eval.py . || exit 1
mkdir -p cleffy && cp "$R"/cleffy/*.py cleffy/ || exit 1
$CB sessions 2>&1 | grep -q $S || { log "no $S runtime; this launcher only reuses the kept one"; exit 1; }
SUP=${SUP:-cleffy1-launch}
systemctl --user is-active -q "$SUP" || { log "the cleffy1 supervisor ($SUP) is not running"; exit 1; }
cat > busy.py <<'E'
import os
run = open("/content/run.log").read() if os.path.exists("/content/run.log") else ""
print("@@" + ("idle" if "RUN-DONE" in run else "busy"))
E
timeout 300 $CB exec -s $S -f busy.py --timeout 200 2>&1 | grep -q "@@idle" || { log "the runtime is still running something"; exit 1; }
up(){ for t in 1 2 3; do r=$(timeout 600 $CB upload -s $S "$1" "$2" 2>&1); echo "$r" | grep -q Uploaded && return 0; sleep 10; done; log "upload failed: $1: $(echo "$r" | tail -3 | cut -c1-300)"; exit 1; }
for f in ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2.sha256 setup_head.sh start_head.py poll_head.py go_head.py train_head.py teacher_eval.py; do
  up $f /content/$f
done
printf 'import os\nos.makedirs("/content/cleffy", exist_ok=True)\nprint("@@ok")\n' > mkdir_head.py
timeout 300 $CB exec -s $S -f mkdir_head.py --timeout 200 2>&1 | grep -q "@@ok" || { log "could not create /content/cleffy"; exit 1; }
for f in cleffy/*.py; do up $f /content/$f; done
log "uploaded"
timeout 120 $CB exec -s $S -f start_head.py --timeout 100 2>&1 | tail -4
for i in $(seq 1 40); do
  out=$(timeout 900 $CB exec -s $S -f poll_head.py --timeout 600 2>&1)
  echo "$out" | grep -q SETUP-DONE && break
  echo "$out" | grep -qE "Traceback|FAILED|rror" && { log "SETUP FAILED"; echo "$out" | tail -15; exit 1; }
  sleep 30
done
echo "$out" | grep -q SETUP-DONE || { log "setup timeout"; exit 1; }
echo "$out" | tail -4
GO=go_head.py
if [ -n "$HEAD_ARGS" ]; then   # exec runs a local file remotely, so the override travels inside it
  python3 -c 'import json, os; print("import os\nos.environ[\"HEAD_ARGS\"] = " + json.dumps(os.environ["HEAD_ARGS"]))' > go_head_env.py
  cat go_head.py >> go_head_env.py; GO=go_head_env.py
fi
timeout 300 $CB exec -s $S -f $GO --timeout 200 2>&1 | tail -2
log "head training started; the cleffy1 supervisor watches it"
