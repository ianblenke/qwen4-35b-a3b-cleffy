import subprocess, os
subprocess.Popen("cd /content && rm -f run_s.log && bash /content/score_s.sh", shell=True, start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=dict(os.environ))
print("STARTED")
