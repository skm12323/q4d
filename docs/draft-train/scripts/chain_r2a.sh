#!/usr/bin/env bash
# MTP-FT2: resume arm R2A (full-vocab head, K=5) to the end of its schedule (R2B stopped at step 43 by decision)
set -u
cd $HOME/draft-train
until grep -q "chain_r2 end" res/chain_r2.out 2>/dev/null; do sleep 20; done
rm -f runs/R2A_full/STOP
export EXTRA=""
for w in 4 5 6 7; do
  [ -f runs/R2A_full/final.pt ] && break
  bash scripts/gpuwin.sh mt_R2A_full_$w scripts/wmtrain2.sh R2A_full 5e-5 700 > res/mt_R2A_full_$w.out 2>&1
  tail -3 res/mt_R2A_full_$w.out
  grep -q "rc=0" res/mt_R2A_full_$w.out || { echo "window $w failed"; break; }
done
echo "chain_r2a end"
