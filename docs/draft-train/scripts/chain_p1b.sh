#!/usr/bin/env bash
# after exports: build P1 sub-vocabularies (CPU) and run the sub-vocab replay sweep window
set -u
cd $HOME/draft-train
until grep -q "chain_p1a end" res/chain_p1a.out; do sleep 20; done
nice -n 10 ./venv/bin/python scripts/build_subvocab_p1.py feats/train/index.jsonl,feats/train_p1/index.jsonl feats/dev240/index.jsonl \
  data/meta_p1.jsonl $HOME/models/draft/Qwen4-35B-A3B-hfmeta-flat/vocab.json data/sub_p1_ \
  --extra eng96kz=data/eng_sub96kz.i32 --extra p0_32k=data/sub32k.npy > res/subvocab_p1.log 2>&1
echo "subvocab rc=$?"
bash scripts/gpuwin.sh p1sub scripts/wsub.sh > res/p1sub.out 2>&1
tail -3 res/p1sub.out
echo "chain_p1b end"
