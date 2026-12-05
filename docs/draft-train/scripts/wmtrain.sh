#!/usr/bin/env bash
# MTP-FT training window (resumable). usage: wmtrain.sh <run> <lr> [max_sec]  (EXTRA env for more flags)
set -u
cd $HOME/draft-train
RUN=$1; LR=$2; MAXS=${3:-720}
systemd-run --user --scope -q -p MemoryMax=56G --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ./venv/bin/python tools/mtp_train.py --feats feats/mtp_train_p1,feats/mtp_train_p0 --labels feats/train_p1,feats/train \
  --meta data/meta_p1.jsonl --init mtp/mtp_bf16.pt --out runs/$RUN --exclude data/mtp_code_eval.ids \
  --eval-feats feats/mtp_dev240 --eval-labels feats/dev240 --eval-every 25 --eval-seqs 60 --lr $LR --max-sec $MAXS ${EXTRA:-} \
  >> res/mtrain_$RUN.log 2>&1
echo "train $RUN rc=$?"; grep -E "^(start|exit|eval|ckpt)" res/mtrain_$RUN.log | tail -5 | cut -c1-250
