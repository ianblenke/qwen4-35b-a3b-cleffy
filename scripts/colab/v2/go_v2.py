import subprocess, os
subprocess.Popen("cd /content && rm -f run_v2.log && bash /content/v2.sh", shell=True, start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                 env=dict(os.environ, V2_EPOCHS="1.0", V2_HOURS="15", V2_TEACHERS="1"))
print("STARTED")
