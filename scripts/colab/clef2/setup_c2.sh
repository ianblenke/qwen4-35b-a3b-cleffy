set -e
# Setup for the Clef-2 comparison on a fresh runtime: packages, then Cloudflare/clef-2 (about 114 GB).
cd /content
mkdir -p eval-v2 && mv -f ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2/ && sha256sum -c eval-v2.sha256
pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; cat constraints.txt
pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors huggingface_hub pillow tiktoken xgrammar
pip -q install -c constraints.txt flash-linear-attention && echo FLA-OK || echo FLA-MISSING
python -c "from transformers import Qwen4MoeForConditionalGeneration; import PIL, xgrammar; print('IMPORT-OK', PIL.__version__)"
echo PIP-DONE $(date +%s)
HF_HUB_OFFLINE=0 hf download Cloudflare/clef-2 --local-dir /content/models/clef2 --quiet
du -sh /content/models/*
echo SETUP-DONE $(date +%s)
