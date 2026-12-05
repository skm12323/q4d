#!/usr/bin/env bash
# P1 training window (resumable): joint fine-tune, --sel-mode mask, codebook frozen, periodic dev walk-E eval (best kept).
# usage: wtrain.sh <run> <lr> [max_sec]   (SUB, FEATS, EVAL may be overridden via env)
set -u
cd $HOME/draft-train
RUN=$1; LR=$2; MAXS=${3:-720}
SUB=${SUB:-data/sub_p1_sel.npy}
FEATS=${FEATS:-feats/train,feats/train_p1}
EVAL=${EVAL:-feats/dev240}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
systemd-run --user --scope -q -p MemoryMax=56G --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ./venv/bin/python tools/train.py --feats $FEATS --meta data/meta_p1.jsonl --sub $SUB --out runs/$RUN --mode ${MODE:-joint} --lr $LR ${EXTRA:-} \
  --sel-mode mask --eval-feats $EVAL --eval-every 50 --eval-max-seqs 80 --mem-frac 0.6 --ckpt-every-sec 270 --max-sec $MAXS \
  >> res/train_$RUN.log 2>&1
echo "train $RUN rc=$?"; grep -E "^(start|exit|eval|ckpt)" res/train_$RUN.log | tail -6
