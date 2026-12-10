import subprocess, time
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
for i in range(40):
    log = open("/content/setup.log").read()
    if "SETUP-DONE" in log or "Traceback" in log or "rror" in log: break
    time.sleep(10); print(".", end="", flush=True)
print()
print(sh("grep -E 'IMPORT-OK|FLA-|PIP-DONE|FLASH-DL|SETUP-DONE|Traceback|rror|^  File' /content/setup.log | tail -14; du -sh /content/models/* 2>/dev/null"))
