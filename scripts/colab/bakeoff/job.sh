#!/bin/bash
# Teacher bake-off on a G4 runtime. For each model: own environment, own server, the shared test script, then the weights are deleted.
# The next model downloads while the current one is being scored. Markers go to /content/job.log. No tokens or private data are used.
KARPO=b43dd9cdea6c98399ef755b9a1ca32643d1ea1a3
unset UV_SYSTEM_PYTHON   # Colab sets it, and uv then installs into the system Python instead of the active environment
cd /content; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1; mkdir -p models out logs eval-v2
for t in ag_news banking77 clinc150 emotion; do [ -f $t.jsonl ] && mv -f $t.jsonl eval-v2/; done; sha256sum -c eval-v2.sha256 || { echo "FAILED checksum"; exit 1; }
gunzip -kf sample.jsonl.gz
say(){ echo "=== $(date +%T) $*"; }
pip -q install uv "huggingface_hub>=1.5" 2>&1 | tail -1; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; df -h /content | tail -1
get(){ local n=$1 r=$2; ( flock 9; [ -f models/$n/.ok ] && exit 0; say "download $n"; python -c "
from huggingface_hub import snapshot_download, HfApi
print('REVISION $n', HfApi().model_info('$r').sha); snapshot_download('$r', local_dir='models/$n', max_workers=16)" > logs/get-$n.log 2>&1 && touch models/$n/.ok
  grep REVISION logs/get-$n.log; say "downloaded $n $([ -f models/$n/.ok ] && echo ok || echo FAILED) $(du -sh models/$n | cut -f1)" ) 9>models/$n.lock; }
env_karpo(){ uv venv -q --python 3.12 e-karpo && . e-karpo/bin/activate && curl -sL https://raw.githubusercontent.com/machinepulse-ai/karpo-decision/$KARPO/requirements-serve.txt -o k-req.txt && uv pip install -q --index-strategy unsafe-best-match -r k-req.txt && uv pip install -q --no-deps "karpo-decision @ git+https://github.com/machinepulse-ai/karpo-decision@$KARPO"; }
srv_karpo(){ torchrun --standalone --nproc_per_node 1 -m karpo_decision.serve.server --checkpoint models/karpo --port 8001; }
env_strands(){ uv venv -q --python 3.12 e-strands && . e-strands/bin/activate && uv pip install -q strands-decider==0.5.0; }
srv_strands(){ strands-decider serve models/strands --port 8001 --device cuda; }
env_knowline(){ uv venv -q --python 3.12 e-knowline && . e-knowline/bin/activate && uv pip install -q --prerelease=allow "sglang==0.5.21" "transformers==5.12.1" requests; }
srv_knowline(){ bash models/knowline/serve_knowline.sh /content/models/knowline 0 8001; }
one(){ local n=$1 r=$2 next=$3 nr=$4
  if [ -f out/$n/.done ]; then say "$n already done"; return; fi
  get $n $r; [ -f models/$n/.ok ] || { say "MODEL-FAILED $n download"; tail -3 logs/get-$n.log; return; }
  [ -n "$next" ] && get $next $nr &
  ( [ -f e-$n/.ok ] || { env_$n && touch e-$n/.ok; } ) > logs/env-$n.log 2>&1 || { say "MODEL-FAILED $n environment"; tail -4 logs/env-$n.log | cut -c1-300; return; }
  say "$n environment ready"; ( . e-$n/bin/activate; exec setsid bash -c "$(declare -f srv_$n); srv_$n" ) > logs/srv-$n.log 2>&1 & local pid=$!
  for i in $(seq 1 180); do for p in healthz health ping; do curl -sf -m 3 http://127.0.0.1:8001/$p >/dev/null && break 2; done; kill -0 $pid 2>/dev/null || break; sleep 5; done
  say "$n server up=$(kill -0 $pid 2>/dev/null && echo yes || echo NO) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  python eval_http.py http://127.0.0.1:8001 out/$n --workers 4 --limit 3 2>&1 | grep -E "ERROR|EVAL-DONE" ; local w=4; local extra=; [ $n = strands ] && extra="--rows sample.jsonl"
  if python eval_http.py http://127.0.0.1:8001 out/$n --workers $w $extra > logs/eval-$n.log 2>&1 && [ $(cat out/$n/{ag_news,banking77,clinc150,emotion,unseen}.jsonl | wc -l) -ge 6300 ]; then touch out/$n/.done; fi
  grep -E "===|ERROR|EVAL-DONE" logs/eval-$n.log | cut -c1-260; say "$n rows $(wc -l out/$n/*.jsonl | tail -1)"
  pkill -g $(ps -o pgid= $pid | tr -d ' ') 2>/dev/null; kill $pid 2>/dev/null; sleep 5; nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null; sleep 5
  [ -f out/$n/.done ] && rm -rf models/$n e-$n || { say "MODEL-FAILED $n"; tail -5 logs/srv-$n.log | cut -c1-400; }
}
[ -n "$ONLY" ] || { one karpo MachinePulseAI/karpo-decision-31B strands StrandsAgents/strands-decider-31B-gemma4-v2-2611; one strands StrandsAgents/strands-decider-31B-gemma4-v2-2611 knowline PelaAI/KnowLine-35B-A3B-Gen1.5; one knowline PelaAI/KnowLine-35B-A3B-Gen1.5; }
case "$ONLY" in karpo) one karpo MachinePulseAI/karpo-decision-31B;; strands) one strands StrandsAgents/strands-decider-31B-gemma4-v2-2611;; knowline) one knowline PelaAI/KnowLine-35B-A3B-Gen1.5;; esac
wait; tar cf out.tar out logs; say "RUN-DONE $(ls out/*/.done 2>/dev/null | wc -l) of 3"
