import subprocess
print(subprocess.run("cd /content && tar cf out.tar out logs job.log && sha256sum out.tar && ls -la out.tar", shell=True, capture_output=True, text=True, timeout=200).stdout)
