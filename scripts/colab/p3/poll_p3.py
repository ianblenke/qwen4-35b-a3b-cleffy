import subprocess, time
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
for i in range(40):
    log = open("/content/setup_p3.log").read()
    if "SETUP-DONE" in log or "Traceback" in log or "rror" in log or "FAILED" in log or "FAILED" in log: break
    time.sleep(10); print(".", end="", flush=True)
print()
print(sh("grep -E 'OK|FAILED|PIP-DONE|SETUP-DONE|Traceback|rror|^  File|\\.jsonl|head' /content/setup_p3.log | tail -14; du -sh /content/models/* 2>/dev/null"))
