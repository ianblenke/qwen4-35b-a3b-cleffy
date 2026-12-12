import subprocess, json
# only the new results, not the inputs restored into out/ at setup
print("@@" + json.dumps(subprocess.run("cp /content/label.log /content/run.log /content/out/phase3/ 2>/dev/null; "
      "cd /content && tar czf label-out.tgz out/phase3 $(ls -d out/p3* 2>/dev/null)", shell=True).returncode))
