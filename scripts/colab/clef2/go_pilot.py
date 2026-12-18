import subprocess, os
cmd = ("cd /content && rm -f run.log && mkdir -p out && ("
       "python -I label.py models/clef2 records.jsonl out/pilot.jsonl --ids pilot-ids.txt --budget 32768"
       ") > label_pilot.log 2>&1 || echo FAILED >> run.log; echo RUN-DONE >> run.log")
subprocess.Popen(cmd, shell=True, start_new_session=True,
                 env=dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO",
                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CLEF_OFFLOAD_NGRAM="1"))
print("STARTED")
