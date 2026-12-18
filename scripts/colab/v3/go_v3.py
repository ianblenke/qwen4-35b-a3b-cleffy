import subprocess, os
subprocess.Popen("cd /content && rm -f run_v3.log && bash /content/v3.sh", shell=True, start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                 env=dict(os.environ, V3_EPOCHS="1.0", V3_HOURS="12"))
print("STARTED")
