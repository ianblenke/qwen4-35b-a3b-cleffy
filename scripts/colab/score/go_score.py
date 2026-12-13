import subprocess
subprocess.Popen("cd /content && rm -f run4.log && bash /content/score.sh", shell=True, start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
print("STARTED")
