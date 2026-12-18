import subprocess
subprocess.Popen("cd /content && rm -f run_c2.log && bash /content/c2.sh", shell=True, start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
print("STARTED")
