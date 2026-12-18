import subprocess
print(subprocess.run("cd /content && rm -f pilot-out.tar && tar cf pilot-out.tar label_pilot.log out/pilot.jsonl && ls -la pilot-out.tar && sha256sum pilot-out.tar",
                     shell=True, capture_output=True, text=True, timeout=300).stdout)
