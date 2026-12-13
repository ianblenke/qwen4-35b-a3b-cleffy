import subprocess
subprocess.Popen("bash /content/setup_score.sh > /content/setup_score.log 2>&1", shell=True, start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | sed -n 2p; df -h /content | tail -1; nproc; python -V",
                     shell=True, capture_output=True, text=True).stdout)
