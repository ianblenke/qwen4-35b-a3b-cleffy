#!/usr/bin/env python3
"""Watch the labelling run on Colab: bring outputs home every FETCH_MIN minutes, stop the runtime when done, failed,
stuck or over the cap. Outputs land in checkpoints/label/ (out/ holds the jsonl files, label-out.tgz the archive)."""
import json, os, subprocess, sys, time

CB, S = os.path.expanduser("~/.local/bin/colab-headless"), os.environ.get("SESSION", "cleffy1")
ROOT = os.path.expanduser("~/qwen4-35b-a3b-clef")
# WORK holds pack.py (and cmd.py); OUT receives the fetched outputs. A later session passes its own folders.
WORK = f"{ROOT}/{os.environ.get('WORK_DIR', 'work/label')}"
OUT = f"{ROOT}/{os.environ.get('OUT_DIR', 'checkpoints/label')}"
os.makedirs(OUT, exist_ok=True)
POLL, STALL = 180, 30 * 60
CAP = float(os.environ.get("CAP_H", "23")) * 3600   # Colab ends a runtime about 24 h after allocation
# The G4 is hard to get, so by default a finished or failed run keeps the runtime for the next attempt
# (the supervisor keeps polling, which also keeps the session active). KEEP=0 restores stop-on-finish.
KEEP = os.environ.get("KEEP", "1") == "1"
FETCH = float(os.environ.get("FETCH_MIN", "30")) * 60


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
    if remote(open(f"{WORK}/pack.py").read(), 600) != 0:
        log("pack failed"); return False
    r = cli(["download", "-s", S, "/content/label-out.tgz", f"{OUT}/label-out.tgz.part"], 1800)
    if r.returncode == 0 and subprocess.run(["tar", "tzf", f"{OUT}/label-out.tgz.part"], capture_output=True).returncode == 0:
        os.replace(f"{OUT}/label-out.tgz.part", f"{OUT}/label-out.tgz")
        subprocess.run(["tar", "xzf", f"{OUT}/label-out.tgz", "-C", OUT])
        n = subprocess.run(f"wc -l {OUT}/out/*.jsonl 2>/dev/null | tail -1", shell=True, capture_output=True, text=True).stdout.strip()
        log(f"fetched ({n})")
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


STATUS = ('import json, os\n'
          'run=open("/content/run.log").read() if os.path.exists("/content/run.log") else ""\n'
          'log=open("/content/label.log", errors="replace").read() if os.path.exists("/content/label.log") else ""\n'
          'lines=[l for l in log.splitlines() if l.strip() and not l.startswith(("Loading", "[transformers]"))]\n'
          'print("@@" + json.dumps(dict(run=run, last=lines[-1:], tb="Traceback (most recent call last)" in log, size=len(log))))')

def finish(why, code):
    if not KEEP:
        stop(why, code)
    fetch()
    log(f"RUN ENDED ({why}); runtime kept for the next run")
    open(f"{OUT}/RUN-ENDED", "w").write(why + "\n")


start, fails, size, moved, fetched, ended = time.time(), 0, -1, time.time(), time.time(), False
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
        if not ended:
            log("label.log: " + (st["last"][0][:200] if st["last"] else ""))
            if st["size"] != size:
                size, moved = st["size"], time.time()
            if "RUN-DONE" in st["run"]:
                finish("finished" + (" with a failure" if "FAILED" in st["run"] else ""), 1 if "FAILED" in st["run"] else 0)
                ended = True
            elif time.time() - moved > STALL:
                finish("no progress for 30 min", 1)
                ended = True
            elif time.time() - fetched > FETCH:
                fetch(); fetched = time.time()
        elif "RUN-DONE" not in st["run"] and st["size"] != size:
            log("a new run started in the kept runtime"); ended, size, moved = False, st["size"], time.time()
    if time.time() - start > CAP:
        stop("cap reached", 1)
    time.sleep(POLL)
