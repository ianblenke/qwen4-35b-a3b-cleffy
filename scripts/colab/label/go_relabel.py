import subprocess, os
# Second Clef pass in the kept runtime: label every procedural record Clef has not labelled yet.
# clef-ids-2.txt = the first pass's selection plus all remaining procedural ids; label.py skips the ids already in
# out/clef.jsonl, so this appends to the same file and resumes after an interruption.
cmd = ("cd /content && rm -f run.log && cp -f clef-ids-2.txt out/ && ("
       "python -I label.py models/clef records.jsonl out/clef.jsonl --ids out/clef-ids-2.txt --budget 32768"
       ") > label.log 2>&1 || echo FAILED >> run.log; echo RUN-DONE >> run.log")
subprocess.Popen(cmd, shell=True, start_new_session=True,
                 env=dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO",
                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
print("STARTED")
