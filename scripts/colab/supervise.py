#!/usr/bin/env python3
"""Watch the teacher baseline on Colab: bring results home every poll, stop the runtime when done, failed, stuck or over the cap."""
import json, os, subprocess, sys, time

CB, S = os.path.expanduser("~/.local/bin/colab-headless"), "cleffy0"
ROOT = os.path.expanduser("~/qwen4-35b-a3b-clef")
WORK, OUT = f"{ROOT}/work/g4", f"{ROOT}/checkpoints/teacher-baseline"
os.makedirs(OUT, exist_ok=True)
POLL, STALL, CAP = 180, 30 * 60, float(os.environ.get("CAP_H", "2.5")) * 3600

def log(msg):
    print(time.strftime("%F %T"), msg, flush=True)

def cli(args, timeout):
    try:
        return subprocess.run([CB, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 1, "", "timeout")

def remote(code, timeout=300):
    path = f"{WORK}/cmd.py"
    with open(path, "w") as f:
        f.write(code)
    r = cli(["exec", "-s", S, "-f", path, "--timeout", str(timeout)], timeout + 120)
    for line in r.stdout.splitlines():
        if line.startswith("@@"):
            return json.loads(line[2:])
    return None

def fetch():
    if remote(open(f"{WORK}/pack.py").read(), 300) != 0:
        return False
    r = cli(["download", "-s", S, "/content/teacher.tgz", f"{OUT}/teacher.tgz.part"], 900)
    if r.returncode == 0 and subprocess.run(["tar", "tzf", f"{OUT}/teacher.tgz.part"], capture_output=True).returncode == 0:
        os.replace(f"{OUT}/teacher.tgz.part", f"{OUT}/teacher.tgz")
        subprocess.run(["tar", "xzf", f"{OUT}/teacher.tgz", "-C", OUT])
        return True
    log(f"download failed: {r.stderr[-200:]}")
    return False

def stop(why, code=0):
    fetch()
    log(f"stopping runtime: {why}")
    for _ in range(5):
        cli(["stop", "-s", S], 300)
        if S not in cli(["sessions"], 300).stdout:
            log("runtime stopped")
            break
        time.sleep(60)
    sys.exit(code)

STATUS = ('import json, os, glob\n'
          'run=open("/content/run.log").read() if os.path.exists("/content/run.log") else ""\n'
          'logs={p: open(p, errors="replace").read() for p in glob.glob("/content/out-*.log")}\n'
          'last={p: [l for l in t.splitlines() if l.strip()][-1:] for p, t in logs.items()}\n'
          'tb=any("Traceback (most recent call last)" in t for t in logs.values())\n'
          'print("@@" + json.dumps(dict(run=run, last=last, tb=tb, size=sum(len(t) for t in logs.values()))))')

start, fails, size, moved = time.time(), 0, -1, time.time()
while True:
    st = remote(STATUS)
    if st is None:
        fails += 1
        log(f"status failed ({fails})")
        if fails >= 5 and S not in cli(["sessions"], 300).stdout:
            log("RUNTIME GONE"); sys.exit(1)
        if fails >= 10:
            stop("unreachable", 1)
    else:
        fails = 0
        log(" | ".join(os.path.basename(p) + ": " + (l[0] if l else "") for p, l in st["last"].items()))
        if st["size"] != size:
            size, moved = st["size"], time.time()
        if "RUN-DONE" in st["run"]:
            stop("finished" + (" with a failure" if "FAILED" in st["run"] else ""), 1 if "FAILED" in st["run"] else 0)
        if st["tb"] and "FAILED" in st["run"]:
            stop("Traceback", 1)
        if time.time() - moved > STALL:
            stop("no progress for 30 min", 1)
    if time.time() - start > CAP:
        stop("cap reached", 1)
    time.sleep(POLL)
