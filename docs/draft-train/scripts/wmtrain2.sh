#!/usr/bin/env bash
# MTP-FT2 training window (resumable): init M2, K=5 self-rollout, weights 1:1:1:0.8:0.5, P1 train (code eval held out)
# usage: wmtrain2.sh <run> <lr> [max_sec]   (EXTRA env: e.g. "--sub data/sub64k_p1.i32")
set -u
cd $HOME/draft-train
RUN=$1; LR=$2; MAXS=${3:-700}
systemd-run --user --scope -q -p MemoryMax=56G --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ./venv/bin/python tools/mtp_train.py --feats feats/mtp_train_p1 --labels feats/train_p1 \
  --meta data/meta_p1.jsonl --init runs/M2_lr1e4/final.pt --out runs/$RUN --exclude data/mtp_code_eval.ids \
  --eval-feats feats/mtp_dev240 --eval-labels feats/dev240 --eval-every 24 --eval-seqs 60 --K 5 --wk 1,1,1,0.8,0.5 \
  --lr $LR --max-sec $MAXS ${EXTRA:-} >> res/mtrain_$RUN.log 2>&1
echo "train $RUN rc=$?"; grep -E "^(start|exit|eval|ckpt)" res/mtrain_$RUN.log | tail -5 | cut -c1-250
