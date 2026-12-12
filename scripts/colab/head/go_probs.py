import subprocess
subprocess.Popen("cd /content && rm -f run2.log && bash /content/score_probs.sh", shell=True, start_new_session=True)
print("STARTED")
