import subprocess
print(subprocess.run("grep -E '^===|FAILED|ALL-FINISHED|Traceback|Error|^(ag_news|banking77|clinc150|emotion|ui|visual)' /content/c2.log | cut -c1-240 | tail -8; tail -2 /content/c2.log | cut -c1-200; cat /content/run_c2.log 2>/dev/null; nvidia-smi --query-gpu=memory.used --format=csv,noheader",
                     shell=True, capture_output=True, text=True, timeout=30).stdout)
