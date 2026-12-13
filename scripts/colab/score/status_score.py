import subprocess
print(subprocess.run("tail -c 600 /content/score.log | tr '\\r' '\\n' | tail -4 | cut -c1-230; cat /content/run4.log 2>/dev/null; ls -la /content/p3b-score 2>/dev/null | head",
                     shell=True, capture_output=True, text=True, timeout=30).stdout)
