import subprocess, os
# Phase-2 gate: train a new head on frozen Qwen4. Progress goes to label.log and run.log, which the labelling
# supervisor already watches; the head, evaluations and summary are copied into out/p2 for it to bring home.
# The checkpoint (head + optimizer, about 1.3 GB) stays in /content/p2; a relaunch resumes from it.
args = os.environ.get("HEAD_ARGS", "--epochs 1 --max-hours 6 --budget 32768 --eval-every 60 --heldout-max 1000")
cmd = ("cd /content && rm -f run.log && ("
       f"python -I train_head.py models/qwen4 records.jsonl out eval-v2 p2 {args}"
       ") > label.log 2>&1 || echo FAILED >> run.log; "
       "mkdir -p out/p2 && cp -r p2/head p2/summary.json p2/evals.jsonl out/p2/ 2>/dev/null; echo RUN-DONE >> run.log")
subprocess.Popen(cmd, shell=True, start_new_session=True,
                 env=dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO",
                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
print("STARTED")
