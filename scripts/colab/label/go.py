import subprocess, os
# Clef-flash labels everything; Clef relabels the selected share; then the CLINC150 eval with the fixed oos option.
# Each step resumes from its output file, so a relaunch continues where a stopped session left off.
cmd = ("cd /content && rm -f run.log && mkdir -p out && ("
       "python -I label.py models/clef-flash records.jsonl out/clef-flash.jsonl --budget 65536 && "
       "python -I select_second_teacher.py records.jsonl out/clef-flash.jsonl out/clef-ids.txt --max 20000 && "
       "python -I label.py models/clef records.jsonl out/clef.jsonl --ids out/clef-ids.txt --budget 32768 && "
       "for t in clef-flash clef; do python -I teacher_eval.py models/$t eval-v2 out/eval-v2/$t --tasks clinc150 --batch 8 || exit 1; done"
       ") > label.log 2>&1 || echo FAILED >> run.log; echo RUN-DONE >> run.log")
subprocess.Popen(cmd, shell=True, start_new_session=True,
                 env=dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO",
                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
print("STARTED")
