#!/usr/bin/env bash
# window 2a: PyTorch replay on the repro features (original weights): tap/layer checks + anchor alignment data
set -u
cd $HOME/draft-train
PY=./venv/bin/python
R="$PY tools/replay.py --cats data/repro.jsonl"
$R --feats feats/repro_mixed --out res/rp_orig_mixed 2>&1 | tail -8
$R --feats feats/repro_stock --out res/rp_orig_stock 2>&1 | tail -3
S=19,20,21,23,24,25,27,28,29,31,32,33,35,36,37
$R --feats feats/repro_sweep --stored $S --layers 19,23,27,31,35 --out res/rp_orig_sweepm1 2>&1 | tail -3
$R --feats feats/repro_sweep --stored $S --layers 21,25,29,33,37 --out res/rp_orig_sweepp1 2>&1 | tail -3
$R --feats feats/repro_sweep --stored $S --layers 20,24,28,32,36 --out res/rp_orig_sweep0 2>&1 | tail -3
