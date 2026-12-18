import subprocess
print(subprocess.run("cd /content; cat run_s.log 2>/dev/null; grep -E '^===|SCORE-|Traceback|Error' score_s.log | tail -4 | cut -c1-200; tail -c 300 score_s.log | tr '\\r' '\\n' | tail -2 | cut -c1-200; nvidia-smi --query-gpu=memory.used --format=csv,noheader",
                     shell=True, capture_output=True, text=True, timeout=30).stdout)
