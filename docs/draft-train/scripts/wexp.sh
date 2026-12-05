#!/usr/bin/env bash
# P1 feature export window (teacher-forced prefill + argmax check, tap-fixed llama.cpp), resumable per sequence.
# usage: wexp.sh <in.jsonl> <out feat dir> [max_sec]
set -u
cd $HOME/draft-train
IN=$1; OUT=$2; MAXS=${3:-660}
SC="systemd-run --user --scope -q -p MemoryMax=56G"
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
mkdir -p $OUT
START=$(./venv/bin/python -c "
import json,os
p='$OUT/index.jsonl'
print(max([json.loads(l)['i'] for l in open(p)], default=-1)+1 if os.path.exists(p) else 0)")
N=$(wc -l < $IN)
echo "export $IN -> $OUT start=$START of $N"
[ $START -ge $N ] && { echo "nothing to do"; exit 0; }
QWEN4_TAP=mixed EXP_IN=$IN EXP_OUT=$OUT EXP_ARGMAX=1 EXP_START=$START EXP_MAX_SEC=$MAXS $SC tools/feat_export \
  -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 2048 -b 2048 -ub 512 > res/exp_$(basename $OUT)_$START.log 2>&1
echo "rc=$?"; tail -1 res/exp_$(basename $OUT)_$START.log
