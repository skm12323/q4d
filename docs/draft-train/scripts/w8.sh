#!/usr/bin/env bash
# window 8 (added after the takeover): learning-rate probe. 1e-5 runs A/B left dev E unchanged, so rerun both
# variants at lr 1e-4 (same data/seed/steps) and replay dev + a 74-seq prose train slice (feats/trn74) (memorisation vs generalisation).
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PY=./venv/bin/python
TR="--feats feats/train --meta data/meta.jsonl --sub data/sub32k.npy --deterministic"
$PY tools/train.py $TR --out runs/D_joint_lr1e4 --mode joint --lr 1e-4 --max-sec 300 > res/train_D_joint_lr1e4.log 2>&1
echo "train D rc=$? t=$(el)"; grep -E "^exit|^ckpt" res/train_D_joint_lr1e4.log | tail -2
rem=$(( 560 - $(el) ))
$PY tools/train.py $TR --out runs/E_proj_lr1e4 --mode proj --lr 1e-4 --max-sec $rem > res/train_E_proj_lr1e4.log 2>&1
echo "train E rc=$? t=$(el)"; grep -E "^exit|^ckpt" res/train_E_proj_lr1e4.log | tail -2
R="$PY tools/replay.py --cats data/meta.jsonl --sub data/sub32k.npy"
for r in D_joint_lr1e4 E_proj_lr1e4; do
  if [ -f runs/$r/final.safetensors ] && [ $(el) -lt 660 ]; then
    $R --feats feats/dev --weights runs/$r/final.safetensors --out res/dev_${r}_sub > /dev/null 2>&1; echo "replay dev $r rc=$? t=$(el)"
  fi
done
if [ $(el) -lt 680 ]; then $R --feats feats/trn74 --out res/trn74_orig_sub > /dev/null 2>&1; echo "replay trn74 orig rc=$? t=$(el)"; fi
if [ -f runs/D_joint_lr1e4/final.safetensors ] && [ $(el) -lt 700 ]; then
  $R --feats feats/trn74 --weights runs/D_joint_lr1e4/final.safetensors --out res/trn74_D_sub > /dev/null 2>&1; echo "replay trn74 D rc=$? t=$(el)"
fi
if [ $(el) -lt 720 ]; then $R --feats feats/trn74 --weights runs/B_joint/final.safetensors --out res/trn74_B_sub > /dev/null 2>&1; echo "replay trn74 B rc=$? t=$(el)"; fi
echo "w8 end t=$(el)"
