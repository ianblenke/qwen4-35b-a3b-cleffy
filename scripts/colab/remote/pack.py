import subprocess, json
print("@@" + json.dumps(subprocess.run("cp /content/out-*.log /content/run.log /content/out/ 2>/dev/null; tar czf /content/teacher.tgz -C /content out", shell=True).returncode))
