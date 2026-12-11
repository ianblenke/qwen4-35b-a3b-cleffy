#!/bin/bash
# Download the pinned phase-1 sources into ~/cleffy/data (data files and cards only, no code).
set -e
cd ~/cleffy; mkdir -p data
H=${HF:-hf}
$H download tasksource/procedural-typed-decisions --repo-type dataset --revision 05ca1d03 --local-dir data/procedural --include "all/*" --include "README.md" --include "provenance.json" --quiet
$H download n4ze3m/typed-decisions-synth --repo-type dataset --revision 7b86c5ed --local-dir data/n4ze3m --include "data/*" --include "README.md" --quiet
$H download helmo/synthetic-typed-decisions --repo-type dataset --revision 1827dc0d --local-dir data/helmo --include "*.jsonl" --include "README.md" --include "LICENSE" --quiet
$H download LocalLLaMA/typed-decisions --repo-type dataset --revision 1d1b0308 --local-dir data/localllama --include "all/*.parquet" --include "README.md" --quiet
$H download PolyAI/banking77 --repo-type dataset --revision 18469841 --local-dir data/banking77 --include "data/train-*" --include "README.md" --quiet
$H download clinc/clinc_oos --repo-type dataset --revision 155b9c71 --local-dir data/clinc --include "plus/train-*" --include "README.md" --quiet
find data -type f -name "*.py" -o -type f -name "*.pyc" | head
du -sh data/*
echo DATA-DONE
