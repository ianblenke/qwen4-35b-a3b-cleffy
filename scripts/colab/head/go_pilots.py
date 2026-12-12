import subprocess, os
subprocess.Popen("cd /content && rm -f run.log && : > label.log && bash /content/pilots.sh", shell=True, start_new_session=True,
                 env=dict(os.environ, PILOT_EPOCHS=os.environ.get("PILOT_EPOCHS", "0.06")))
print("STARTED")
