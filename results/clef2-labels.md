# Clef-2 labels for the phase-1 training set (2026-12-16)

`Cloudflare/clef-2` (rev 0fe0dd34, bf16, n-gram table on the CPU) labelled all 127,041 phase-1 records (sha256 04682f62…, public sources only) on one Colab G4:
18,711 s of labelling at about 9,500 tokens/s (about 5.2 h, roughly 65 compute units including setup). Output `out/clef2.jsonl`
(137,939,612 bytes, sha256 63b26e1f…), not in git. Checked: 127,041 unique ids, none missing, every probability vector sums to 1 and has exactly
the record's options. A 3,000-record stratified pilot ran first (`scripts/colab/clef2/pilot_ids.py`).

Top-1 accuracy against one-hot gold (questions with a one-hot gold only), and mean probability on the gold option:

| Source | Questions | Clef-2 acc / p(gold) | Clef-flash acc / p(gold) | Clef acc / p(gold) (questions it labelled) |
|---|---|---|---|---|
| procedural (18 tasks) | 212,076 | **81.5 / 0.788** | 68.9 / 0.618 | 76.6 / 0.701 (all) |
| n4ze3m | 46,638 | **89.0 / 0.822** | 87.5 / 0.772 | 85.3 / 0.744 (9,684) |
| helmo | 4,318 | 90.8 / 0.882 | 90.4 / 0.851 | 58.2 / 0.521 (134) |
| clinc150 | 20,367 | 99.1 / 0.977 | 99.3 / 0.945 | 90.4 / 0.854 (376) |
| banking77 | 13,276 | 94.1 / 0.914 | 95.5 / 0.897 | 39.0 / 0.288 (187) |

Clef's rows on the classification sources cover only the hard records it relabelled, so they are not comparable. Clef-2 and Clef-flash agree on
top-1 for 95.4% (Banking77), 99.2% (CLINC150), 91.7% (helmo), 88.0% (n4ze3m), 72.5% (procedural).

Reading: Clef-2 is clearly the better teacher on the procedural tasks (+12.6 points over Clef-flash, +4.9 over Clef) and about equal
elsewhere, slightly behind Clef-flash on Banking77 top-1 (-1.4) but with more probability on the gold option. Whether a Cleffy trained on these
labels beats v2 is untested.
