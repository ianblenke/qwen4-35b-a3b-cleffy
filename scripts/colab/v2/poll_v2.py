import subprocess
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout
print(sh("grep -E 'OK|FAILED|PIP-DONE|SETUP-DONE|Traceback|rror|PIL' /content/setup_v2.log | tail -8; du -sh /content/models/* 2>/dev/null"))
