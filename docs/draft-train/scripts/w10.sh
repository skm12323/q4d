#!/usr/bin/env bash
# window 10: selector-objective fix test. F = joint lr1e-4 with --sel-mode mask (no gold injection);
# G = joint lr1e-4 with --sel-w 0 (sub-head CE only). Then evalcons + dev replay.
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PY=./venv/bin/python
TR="--feats feats/train --meta data/meta.jsonl --sub data/sub32k.npy --deterministic --mode joint --lr 1e-4"
$PY tools/train.py $TR --out runs/F_joint_lr1e4_mask --sel-mode mask --max-sec 260 > res/train_F.log 2>&1; echo "train F rc=$? t=$(el)"
$PY tools/train.py $TR --out runs/G_joint_lr1e4_ce --sel-w 0 --max-sec 260 > res/train_G.log 2>&1; echo "train G rc=$? t=$(el)"
W=""; N=""
for r in F_joint_lr1e4_mask G_joint_lr1e4_ce; do [ -f runs/$r/final.safetensors ] && { W="$W,runs/$r/final.safetensors"; N="$N,${r%%_*}"; }; done
if [ -n "$W" ] && [ $(el) -lt 640 ]; then
  $PY tools/evalcons.py --feats feats/dev --feats feats/trn74 --meta data/meta.jsonl --sub data/sub32k.npy --weights ${W#,} --names ${N#,} --max-seqs 40 > res/evalcons_w10.log 2>&1
  echo "evalcons rc=$? t=$(el)"; mv res/evalcons.json res/evalcons_w10.json
fi
for r in F_joint_lr1e4_mask G_joint_lr1e4_ce; do
  if [ -f runs/$r/final.safetensors ] && [ $(el) -lt 700 ]; then
    $PY tools/replay.py --cats data/meta.jsonl --sub data/sub32k.npy --feats feats/dev --weights runs/$r/final.safetensors --out res/dev_${r}_sub > /dev/null 2>&1; echo "replay dev $r rc=$? t=$(el)"
  fi
done
echo "w10 end t=$(el)"
