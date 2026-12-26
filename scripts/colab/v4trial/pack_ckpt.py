"""A copy of the running training's checkpoint as one file. The links keep the files if the trainer replaces the checkpoint meanwhile."""
import subprocess
print(subprocess.run("cd /content && d=$(ls -d run-*/ckpt | grep -v smoke | head -1) && [ -f $d/state.pt ] && rm -rf ckpt-snap ckpt-out.tar && cp -al $d ckpt-snap && tar cf ckpt-out.tar ckpt-snap && rm -rf ckpt-snap && sha256sum ckpt-out.tar", shell=True, capture_output=True, text=True, timeout=500).stdout)
