import subprocess
print(subprocess.run("cd /content && rm -f full-out.tar && tar cf full-out.tar label_full.log out/clef2.jsonl && ls -la full-out.tar && sha256sum full-out.tar && wc -l out/clef2.jsonl",
                     shell=True, capture_output=True, text=True, timeout=600).stdout)
