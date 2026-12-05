#!/usr/bin/env bash
# MTP-FT pilot run M1 (lr 5e-5, K=3, experts frozen) to completion
set -u
cd $HOME/draft-train
RUN=${RUN:-M1_lr5e5}; LR=${LR:-5e-5}
for w in 1 2 3 4 5 6; do
  [ -f runs/$RUN/final.pt ] && break
  bash scripts/gpuwin.sh mt_${RUN}_$w scripts/wmtrain.sh $RUN $LR 720 > res/mt_${RUN}_$w.out 2>&1
  tail -4 res/mt_${RUN}_$w.out
  grep -q "rc=0" res/mt_${RUN}_$w.out || { echo "window $w failed"; break; }
  [ -f runs/$RUN/STOP ] && { echo "stop flag"; break; }
done
echo "chain_m3 end"
