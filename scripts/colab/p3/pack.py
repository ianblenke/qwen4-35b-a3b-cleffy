import subprocess, json
# new results plus the full run's weights (head and adapter, not the optimizer): a fallback if the runtime is lost
print("@@" + json.dumps(subprocess.run(
    "cp /content/label.log /content/run.log /content/out/phase3/ 2>/dev/null; cd /content && "
    "tar czf label-out.tgz out/phase3 $(ls p3-full/ckpt/joint_head.safetensors p3-full/ckpt/joint_head_config.json "
    "p3-full/ckpt/lora.safetensors p3-full/ckpt/lora_config.json 2>/dev/null)", shell=True).returncode))
