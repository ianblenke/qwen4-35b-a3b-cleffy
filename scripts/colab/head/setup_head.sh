set -e
# Phase-2 setup in the kept labelling runtime: it already has records.jsonl, the labels in out/, transformers 5.26.0
# and flash-linear-attention. Adds the full eval-v2 set and Qwen4-35B-A3B (the revision the Ultravox run used).
cd /content
mkdir -p eval-v2 && mv -f ag_news.jsonl banking77.jsonl clinc150.jsonl emotion.jsonl eval-v2/
sha256sum -c eval-v2.sha256
python -c "from transformers import Qwen4MoeForConditionalGeneration; import cleffy.model; print('IMPORT-OK')"
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir /content/models/qwen4 --quiet
echo SETUP-DONE $(date +%s)
