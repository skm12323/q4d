#!/usr/bin/env bash
# window 9: train/eval consistency check (evalcons.py) of orig / B (1e-5) / D (1e-4) on 40 dev + 40 train-slice seqs, all anchors
set -u
cd $HOME/draft-train
T0=$(date +%s)
O=$HOME/models/draft/Qwen4-35B-A3B-Dflash2/model.safetensors
./venv/bin/python tools/evalcons.py --feats feats/dev --feats feats/trn74 --meta data/meta.jsonl --sub data/sub32k.npy \
  --weights $O,runs/B_joint/final.safetensors,runs/D_joint_lr1e4/final.safetensors --names orig,B,D --max-seqs 40 > res/evalcons.log 2>&1
echo "evalcons rc=$? t=$(( $(date +%s) - T0 ))"
echo "w9 end"
