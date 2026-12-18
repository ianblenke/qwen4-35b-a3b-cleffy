set -e
# Setup for Clef-2 labelling on a fresh runtime: records, packages, then Cloudflare/clef-2 (about 114 GB).
cd /content
cat records.part-* > records.jsonl.gz && sha256sum -c records.gz.sha256 && gunzip -f records.jsonl.gz && sha256sum -c records.sha256
pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; cat constraints.txt
pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors huggingface_hub pillow tiktoken xgrammar
pip -q install -c constraints.txt flash-linear-attention && echo FLA-OK || echo FLA-MISSING
python -c "from transformers import Qwen4MoeForConditionalGeneration; import PIL, xgrammar; print('IMPORT-OK', PIL.__version__)"
echo PIP-DONE $(date +%s)
HF_HUB_OFFLINE=0 hf download Cloudflare/clef-2 --revision 0fe0dd34 --local-dir /content/models/clef2 --quiet
du -sh /content/models/*
echo SETUP-DONE $(date +%s)
