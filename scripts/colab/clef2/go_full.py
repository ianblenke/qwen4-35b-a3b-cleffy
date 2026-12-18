import subprocess, os
# marker file run_full.log is separate from the pilot's run.log
cmd = ("cd /content && rm -f run_full.log && mkdir -p out && ("
       "python -I label.py models/clef2 records.jsonl out/clef2.jsonl --budget 32768"
       ") > label_full.log 2>&1 || echo FAILED >> run_full.log; echo RUN-DONE >> run_full.log")
subprocess.Popen(cmd, shell=True, start_new_session=True,
                 env=dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO",
                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CLEF_OFFLOAD_NGRAM="1"))
print("STARTED")
