import subprocess
print(subprocess.run("cd /content && rm -f score-out.tar && tar cf score-out.tar score_s.log run_s.log v3-score/summary.json v3-score/evals.jsonl v3-score/probs.jsonl && ls -la score-out.tar && sha256sum score-out.tar",
                     shell=True, capture_output=True, text=True, timeout=300).stdout)
