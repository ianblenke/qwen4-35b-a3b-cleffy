import os, subprocess, threading
try: os.close(os.open("/content/.job-started", os.O_CREAT | os.O_EXCL))   # a launcher restarted after a power cut must not start the job twice
except FileExistsError: print("STARTED already"); raise SystemExit
subprocess.Popen("cd /content && mkdir -p cleffy && mv -f cleffy__*.py cleffy/ 2>/dev/null; cd /content/cleffy && for f in cleffy__*.py; do mv -f $f ${f#cleffy__}; done; cd /content && cat data.part-* > data.tgz && bash job.sh >> job.log 2>&1", shell=True, executable="/bin/bash", start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
try:   # last resort if the workstation is off when the time is up: the runtime gives itself back
    from google.colab import runtime
    t = threading.Timer(7.6 * 3600, runtime.unassign); t.daemon = True; t.start(); print("SELF-STOP armed")
except Exception as e: print("no self-stop:", repr(e)[:200])
print("STARTED")
