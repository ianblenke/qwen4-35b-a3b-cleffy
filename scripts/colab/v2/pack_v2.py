import subprocess
print(subprocess.run("cd /content && rm -f v2-out.tar && tar cf v2-out.tar v2-run/ckpt $(ls -d v2-run/head v2-run/lora v2-run/summary.json v2-run/evals.jsonl v2-run/probs.jsonl teacher-img-* smoke-run/summary.json 2>/dev/null) && ls -la v2-out.tar && sha256sum v2-out.tar",
                     shell=True, capture_output=True, text=True, timeout=900).stdout)
