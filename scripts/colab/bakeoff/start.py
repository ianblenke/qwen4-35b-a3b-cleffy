import subprocess
subprocess.Popen("cd /content && bash /content/job.sh >> /content/job.log 2>&1", shell=True, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
print("STARTED")
