import subprocess
print(subprocess.run("cd /content; cat run.log 2>/dev/null; tail -c 600 label_pilot.log label_full.log 2>/dev/null | tr '\\r' '\\n' | tail -6 | cut -c1-200; wc -l out/*.jsonl 2>/dev/null; nvidia-smi --query-gpu=memory.used --format=csv,noheader",
                     shell=True, capture_output=True, text=True, timeout=30).stdout)
