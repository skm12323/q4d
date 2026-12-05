#!/usr/bin/env bash
# P1 training chain: run H (lr 5e-5) to completion, then I (lr 1e-4), each as consecutive gpuwin leases, then final eval.
# usage: chain_p1c.sh   (data/sub_p1_sel.npy must exist)
set -u
cd $HOME/draft-train
for spec in "P1H_lr5e5 5e-5" "P1I_lr1e4 1e-4"; do
  set -- $spec; RUN=$1; LR=$2
  for w in $(seq 1 6); do
    [ -f runs/$RUN/final.safetensors ] && break
    bash scripts/gpuwin.sh t_${RUN}_$w scripts/wtrain.sh $RUN $LR 720 > res/t_${RUN}_$w.out 2>&1
    tail -4 res/t_${RUN}_$w.out
    grep -q "rc=0" res/t_${RUN}_$w.out || { echo "train $RUN window $w failed"; break; }
  done
done
echo "chain_p1c end"
