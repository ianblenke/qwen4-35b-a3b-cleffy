set -e
# setup for the v3 scoring run on a fresh runtime: inputs uploaded in parts, then packages and the Qwen4 model.
cd /content
cat records.part-* > records.jsonl.gz && sha256sum -c records.gz.sha256 && gunzip -f records.jsonl.gz && sha256sum -c records.sha256
cat state.part-* > state.tgz && sha256sum -c state.tgz.sha256 && tar xzf state.tgz && ls -la out; test -s out/clef-flash.jsonl
cat v3w.part-* > v3w.tgz && sha256sum -c v3w.tgz.sha256 && tar xzf v3w.tgz && ls -la v3w/head v3w/lora
mkdir -p eval-v2 && mv -f ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2/ && sha256sum -c eval-v2.sha256
pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; cat constraints.txt
pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors huggingface_hub "peft==0.22.0" pillow
pip -q install -c constraints.txt flash-linear-attention && echo FLA-OK || echo FLA-MISSING
python -c "from transformers import Qwen4MoeForConditionalGeneration; import peft, cleffy.model; print('IMPORT-OK', peft.__version__)"
python -c "import PIL; print('PIL', PIL.__version__)"; fc-list 2>/dev/null | grep -ci dejavu || true
echo PIP-DONE $(date +%s)
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir /content/models/qwen4 --quiet
du -sh /content/models/*
echo SETUP-DONE $(date +%s)
