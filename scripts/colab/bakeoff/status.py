import subprocess
print(subprocess.run("grep -E '===|FAILED|REVISION|ERROR|RUN-DONE' /content/job.log | cut -c1-240 | tail -7; wc -l /content/out/*/*.jsonl 2>/dev/null | tail -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h /content | tail -1 | awk '{print $4\" free\"}'",
      shell=True, capture_output=True, text=True, timeout=30).stdout)
