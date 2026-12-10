set -e
cd /content
tar xzf eval.tgz
pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; cat constraints.txt
pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors huggingface_hub
pip -q install -c constraints.txt flash-linear-attention && echo FLA-OK || echo FLA-MISSING
python -c "from transformers import Qwen3_5ForConditionalGeneration; print('IMPORT-OK')"
echo PIP-DONE $(date +%s)
hf download Cloudflare/clef-flash --revision 22b75507 --local-dir /content/models/clef-flash --quiet
echo FLASH-DL $(date +%s)
hf download Cloudflare/clef --revision 171287b2 --local-dir /content/models/clef --quiet
echo SETUP-DONE $(date +%s)
