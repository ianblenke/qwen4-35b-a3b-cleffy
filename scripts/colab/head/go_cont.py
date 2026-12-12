import subprocess, os
subprocess.Popen("cd /content && rm -f run3.log && bash /content/cont.sh", shell=True, start_new_session=True,
                 env=dict(os.environ, CONT_EPOCHS=os.environ.get("CONT_EPOCHS", "0.8"), CONT_HOURS=os.environ.get("CONT_HOURS", "15.5")))
print("STARTED")
