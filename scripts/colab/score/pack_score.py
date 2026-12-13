import subprocess
print(subprocess.run("cd /content && rm -f score-out.tgz && tar czf score-out.tgz p3b-score/summary.json p3b-score/evals.jsonl p3b-score/probs.jsonl && ls -la score-out.tgz && sha256sum score-out.tgz",
                     shell=True, capture_output=True, text=True, timeout=300).stdout)
