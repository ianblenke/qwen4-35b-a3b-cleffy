import subprocess, os
subprocess.Popen("cd /content && rm -f run.log && bash /content/full.sh", shell=True, start_new_session=True,
                 env=dict(os.environ, FULL_EPOCHS=os.environ.get("FULL_EPOCHS", "0.8"), FULL_HOURS=os.environ.get("FULL_HOURS", "15.5")))
print("STARTED")
