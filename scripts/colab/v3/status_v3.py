import subprocess
print(subprocess.run("grep -E '^===|SMOKE|TRAIN-|ALL-FINISHED|^step|EVAL |eval |resumed|Traceback|Error|error' /content/v3.log | tail -6 | cut -c1-260; cat /content/run_v3.log 2>/dev/null; ls -la --time-style=+%T /content/v3-run/ckpt 2>/dev/null | tail -3; nvidia-smi --query-gpu=memory.used --format=csv,noheader",
                     shell=True, capture_output=True, text=True, timeout=30).stdout)
