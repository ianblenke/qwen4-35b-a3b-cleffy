import subprocess
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout
print(sh("grep -E 'OK|FAILED|PIP-DONE|SETUP-DONE|Traceback|rror' /content/setup_c2l.log | tail -6; du -sh /content/models/* 2>/dev/null"))
