#!/usr/bin/env bash
# finish run P1H (lr 5e-5) only; I is held until the H checkpoint is diagnosed (gate rule)
set -u
cd $HOME/draft-train
while [ -n "$(ps -eo args | grep '[g]puwin.sh t_P1H_lr5e5_1')" ]; do sleep 15; done
for w in 2 3 4; do
  [ -f runs/P1H_lr5e5/final.safetensors ] && break
  bash scripts/gpuwin.sh t_P1H_lr5e5_$w scripts/wtrain.sh P1H_lr5e5 5e-5 720 > res/t_P1H_lr5e5_$w.out 2>&1
  tail -3 res/t_P1H_lr5e5_$w.out
done
echo "chain_h end"
