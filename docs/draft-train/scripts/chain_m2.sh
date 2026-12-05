#!/usr/bin/env bash
# run h_nextn export windows until all three sets are complete
set -u
cd $HOME/draft-train
for w in 1 2 3 4; do
  bash scripts/gpuwin.sh mexp$w scripts/wmexp.sh > res/mexp$w.out 2>&1; tail -4 res/mexp$w.out
  a=$(wc -l < feats/mtp_train_p0/index.jsonl 2>/dev/null || echo 0); [ "$a" -ge "$(wc -l < feats/train/index.jsonl)" ] && break
done
echo "chain_m2 end"
