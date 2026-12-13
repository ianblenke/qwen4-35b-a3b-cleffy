import subprocess
print(subprocess.run("grep -E '^step|TRAIN|EVAL |resumed' /content/cont.log | tail -2 | cut -c1-230; cat /content/run3.log 2>/dev/null; ls -la --time-style=+%T /content/p3-cont/ckpt 2>/dev/null | tail -4",
                     shell=True, capture_output=True, text=True, timeout=30).stdout)
