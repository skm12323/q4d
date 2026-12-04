#!/usr/bin/env bash
# window 6: training run B (joint fine-tune, deterministic, continuous) + dev replays of A and B
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PY=./venv/bin/python
$PY tools/train.py --feats feats/train --meta data/meta.jsonl --sub data/sub32k.npy --out runs/B_joint --mode joint --lr 1e-5 \
   --deterministic --max-sec 560 > res/train_B_joint.log 2>&1
echo "train B rc=$? t=$(el)"; grep -v Warn res/train_B_joint.log | tail -2
R="$PY tools/replay.py --cats data/meta.jsonl --feats feats/dev --sub data/sub32k.npy"
for r in A_proj B_joint; do
  if [ -f runs/$r/final.safetensors ] && [ $(el) -lt 680 ]; then
    $R --weights runs/$r/final.safetensors --out res/dev_${r}_sub > /dev/null 2>&1; echo "replay $r rc=$? t=$(el)"
  fi
done
echo "w6 end t=$(el)"
