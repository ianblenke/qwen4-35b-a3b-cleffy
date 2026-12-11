import subprocess, json
print("@@" + json.dumps(subprocess.run("cp /content/label.log /content/run.log /content/out/ 2>/dev/null; tar czf /content/label-out.tgz -C /content out", shell=True).returncode))
