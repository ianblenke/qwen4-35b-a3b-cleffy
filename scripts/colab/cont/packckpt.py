import subprocess
print(subprocess.run("cd /content && rm -f ckpt-out.tar && tar cf ckpt-out.tar p3-cont/ckpt && ls -la ckpt-out.tar && sha256sum ckpt-out.tar",
                     shell=True, capture_output=True, text=True, timeout=600).stdout)
