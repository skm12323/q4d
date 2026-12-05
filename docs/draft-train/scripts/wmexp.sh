#!/usr/bin/env bash
# MTP-FT h_nextn export window: dev240, then P1 train, then P0 train (resumable per sequence, EXP_MAX_SEC lease)
set -u
cd $HOME/draft-train
SC="systemd-run --user --scope -q -p MemoryMax=56G"
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
for pair in "feats/dev240/index.jsonl feats/mtp_dev240" "feats/train_p1/index.jsonl feats/mtp_train_p1" "feats/train/index.jsonl feats/mtp_train_p0"; do
  set -- $pair; IN=$1; OUT=$2; mkdir -p $OUT
  START=$(./venv/bin/python -c "
import json,os
p='$OUT/index.jsonl'
print(max([json.loads(l)['i'] for l in open(p)], default=-1)+1 if os.path.exists(p) else 0)")
  N=$(wc -l < $IN); [ $START -ge $N ] && continue
  rem=$(( 640 - $(el) )); [ $rem -lt 60 ] && break
  EXP_NEXTN=1 EXP_IN=$IN EXP_OUT=$OUT EXP_START=$START EXP_MAX_SEC=$rem $SC tools/nextn_export -m $M -fa on -ngl 999 \
    -ot per_layer_token_embd=CPU -c 2048 -b 2048 -ub 512 > res/exp_$(basename $OUT)_$START.log 2>&1
  echo "$OUT start=$START rc=$? t=$(el)"; tail -1 res/exp_$(basename $OUT)_$START.log | cut -c1-160
done
echo "wmexp end t=$(el)"
