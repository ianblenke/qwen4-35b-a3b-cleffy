set -e
# Setup for a fresh runtime: inputs uploaded in parts, then packages and the three models.
cd /content
cat records.part-* > records.jsonl.gz && sha256sum -c records.gz.sha256 && gunzip -f records.jsonl.gz && sha256sum -c records.sha256
cat state.part-* > state.tgz && sha256sum -c state.tgz.sha256 && tar xzf state.tgz && ls -la out out/p2/head
mkdir -p eval-v2 && mv -f ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2/ && sha256sum -c eval-v2.sha256
pip freeze | grep -E "^(torch|torchaudio|torchvision|numpy)==" > constraints.txt; cat constraints.txt
pip -q install -c constraints.txt "transformers==5.26.0" "accelerate>=1.10" safetensors huggingface_hub "peft==0.22.0"
pip -q install -c constraints.txt flash-linear-attention && echo FLA-OK || echo FLA-MISSING
python -c "from transformers import Qwen4MoeForConditionalGeneration; import peft, cleffy.model; print('IMPORT-OK', peft.__version__)"
echo PIP-DONE $(date +%s)
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir /content/models/qwen4 --quiet &
hf download Cloudflare/clef-flash --revision 22b75507 --local-dir /content/models/clef-flash --quiet &
hf download Cloudflare/clef --revision 171287b2 --local-dir /content/models/clef --quiet &
wait
du -sh /content/models/*
echo SETUP-DONE $(date +%s)
