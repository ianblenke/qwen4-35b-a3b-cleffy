import subprocess
print(subprocess.run("cd /content && rm -f v3-out.tar && tar cf v3-out.tar v3.log run_v3.log v3-run/ckpt $(ls -d v3-run/head v3-run/lora v3-run/summary.json v3-run/evals.jsonl v3-run/probs.jsonl teacher-img-* smoke-run/summary.json 2>/dev/null) && ls -la v3-out.tar && sha256sum v3-out.tar",
                     shell=True, capture_output=True, text=True, timeout=900).stdout)
