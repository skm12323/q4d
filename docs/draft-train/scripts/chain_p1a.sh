#!/usr/bin/env bash
# after the generation loop: CPU prep, then export dev240 and train_p1 (each window via gpuwin/flock)
set -u
cd $HOME/draft-train
until grep -q "loop gen end" res/loop_gen.out; do sleep 20; done
bash scripts/prep_p1.sh
bash scripts/loop.sh exp data/export_dev240.jsonl feats/dev240 2
bash scripts/loop.sh exp data/export_train_p1.jsonl feats/train_p1 6
echo "chain_p1a end"
