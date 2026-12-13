import subprocess, os
subprocess.Popen("cd /content && rm -f run3.log && bash /content/cont.sh", shell=True, start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                 env=dict(os.environ, CONT_EPOCHS="0.8", CONT_HOURS="16"))
print("STARTED")
