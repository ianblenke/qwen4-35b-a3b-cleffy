import subprocess
subprocess.Popen("bash /content/setup_head.sh > /content/setup_head.log 2>&1", shell=True, start_new_session=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; free -g | sed -n 2p; df -h /content | tail -1",
                     shell=True, capture_output=True, text=True).stdout)
