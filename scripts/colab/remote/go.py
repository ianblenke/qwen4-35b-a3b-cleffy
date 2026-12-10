import subprocess, os
# Both teachers in sequence; each writes /content/out/<teacher>/ and its own log. RUN-DONE marks the end.
cmd = ("cd /content && for t in clef-flash clef; do "
       "python -I teacher_eval.py models/$t eval out/$t --device cuda --batch 8 > out-$t.log 2>&1 || echo FAILED $t >> run.log; "
       "echo DONE $t $(date +%s) >> run.log; done; echo RUN-DONE >> run.log")
os.makedirs("/content/out", exist_ok=True)
subprocess.Popen(cmd, shell=True, start_new_session=True, env=dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO"))
print("STARTED")
