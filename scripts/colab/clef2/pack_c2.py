import subprocess
print(subprocess.run("cd /content && rm -f c2-out.tar && tar cf c2-out.tar c2.log clef2-text clef2-unseen.json clef2-unseen.jsonl clef2-img && ls -la c2-out.tar && sha256sum c2-out.tar",
                     shell=True, capture_output=True, text=True, timeout=300).stdout)
