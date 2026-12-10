import subprocess
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
print(sh("cat /content/run.log 2>/dev/null; for f in /content/out-*.log; do echo == $f; grep -vE '^(ag_news|banking77|clinc150|emotion) [0-9]+/' $f | tail -4; grep -E '^(ag_news|banking77|clinc150|emotion) [0-9]+/' $f | tail -1; done 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"))
