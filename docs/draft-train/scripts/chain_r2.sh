#!/usr/bin/env bash
# MTP-FT2: wait for the re-export, then arm R2A (full-vocab head) and arm R2B (sub64k head), each to completion
set -u
cd $HOME/draft-train
until grep -q "wmexp end" res/m2exp.out 2>/dev/null; do sleep 20; done
for spec in "R2A_full 5e-5 " "R2B_sub64k 5e-5 --sub data/sub64k_p1.i32"; do
  set -- $spec; RUN=$1; LR=$2; shift 2; export EXTRA="$*"
  for w in 1 2 3 4 5 6 7; do
    [ -f runs/$RUN/final.pt ] && break
    [ -f runs/$RUN/STOP ] && break
    bash scripts/gpuwin.sh mt_${RUN}_$w scripts/wmtrain2.sh $RUN $LR 700 > res/mt_${RUN}_$w.out 2>&1
    tail -3 res/mt_${RUN}_$w.out
    grep -q "rc=0" res/mt_${RUN}_$w.out || { echo "window $w failed"; break; }
  done
done
echo "chain_r2 end"
