#!/usr/bin/env bash
# P1 gate diagnosis: training objective vs greedy-walk acceptance, original vs P1H final, on dev240 (80 seqs),
# a P1 train slice (trnp1_80) and the P0 train slice (trn74). All anchors, selected 64K sub-vocab.
set -u
cd $HOME/draft-train
O=$HOME/models/draft/Qwen4-35B-A3B-Dflash2/model.safetensors
W=${1:-runs/P1H_lr5e5/final.safetensors}
systemd-run --user --scope -q -p MemoryMax=56G ./venv/bin/python tools/evalcons.py --feats feats/dev240 --feats feats/trnp1_80 --feats feats/trn74 \
  --meta data/meta_p1.jsonl --sub data/sub_p1_sel.npy --weights $O,$W --names orig,H --max-seqs 80 > res/evalcons_p1.log 2>&1
echo "evalcons rc=$?"; mv res/evalcons.json res/evalcons_p1.json
echo "wdiag end"
