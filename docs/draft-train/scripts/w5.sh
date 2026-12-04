#!/usr/bin/env bash
# window 5: dev replay of the original draft (full vocab / 32K / Q8 / Q8+32K), then training run A (input projection only)
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PY=./venv/bin/python
R="$PY tools/replay.py --cats data/meta.jsonl --feats feats/dev"
$R --out res/dev_orig_full > /dev/null 2>&1; echo "replay full rc=$? t=$(el)"
$R --out res/dev_orig_sub --sub data/sub32k.npy > /dev/null 2>&1; echo "replay sub rc=$? t=$(el)"
$R --out res/dev_orig_q8 --q8 > /dev/null 2>&1; echo "replay q8 rc=$? t=$(el)"
$R --out res/dev_orig_q8sub --q8 --sub data/sub32k.npy > /dev/null 2>&1; echo "replay q8sub rc=$? t=$(el)"
rem=$(( 735 - $(el) ))
$PY tools/train.py --feats feats/train --meta data/meta.jsonl --sub data/sub32k.npy --out runs/A_proj --mode proj --lr 1e-5 \
   --deterministic --max-sec $rem > res/train_A_proj.w5.log 2>&1
echo "train A rc=$? t=$(el)"; tail -3 res/train_A_proj.w5.log
echo "w5 end t=$(el)"
