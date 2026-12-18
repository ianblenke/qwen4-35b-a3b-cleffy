import subprocess
print(subprocess.run("cd /content; cat run_full.log 2>/dev/null; tail -c 600 label_full.log 2>/dev/null | tr '\\r' '\\n' | tail -4 | cut -c1-200; wc -l out/clef2.jsonl 2>/dev/null; nvidia-smi --query-gpu=memory.used --format=csv,noheader",
                     shell=True, capture_output=True, text=True, timeout=30).stdout)
