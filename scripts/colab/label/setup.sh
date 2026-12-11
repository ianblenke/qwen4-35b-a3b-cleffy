set -e
cd /content
cat records.part-* > records.jsonl.gz && sha256sum -c records.gz.sha256 && gunzip -f records.jsonl.gz && sha256sum -c records.sha256
mkdir -p eval-v2
# resume: outputs brought home from an earlier session (skipped in a kept runtime, which already has newer outputs)
if [ ! -d out ] && ls resume.part-* >/dev/null 2>&1; then cat resume.part-* | tar xzf - && echo RESUMED $(wc -l out/*.jsonl | tail -1); fi
mv -f eval-v2-clinc150.jsonl eval-v2/clinc150.jsonl
pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; cat constraints.txt
pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors huggingface_hub
pip -q install -c constraints.txt flash-linear-attention && echo FLA-OK || echo FLA-MISSING
python -c "from transformers import Qwen3_5ForConditionalGeneration; print('IMPORT-OK')"
echo PIP-DONE $(date +%s)
hf download Cloudflare/clef-flash --revision 22b75507 --local-dir /content/models/clef-flash --quiet
echo FLASH-DL $(date +%s)
hf download Cloudflare/clef --revision 171287b2 --local-dir /content/models/clef --quiet
echo SETUP-DONE $(date +%s)
