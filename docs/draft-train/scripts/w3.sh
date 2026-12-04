#!/usr/bin/env bash
# window 3: generation continued; bench backend sampling (-bs) at np=8 and np=16
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PYC=$HOME/draft-study/venv/bin/python
. scripts/srv.sh
srv_start 8 16384 res/srv_w3_np8bs.log -bs && echo "np8 -bs up t=$(el)"
$PYC scripts/gen.py --prompts data/prompts/train.jsonl --out data/gen/train.jsonl --np 8 --max-sec 100 --tag np8bs
srv_stop; echo "t=$(el)"
srv_start 16 32768 res/srv_w3_np16bs.log -bs && echo "np16 -bs up t=$(el)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
rem=$(( 700 - $(el) )); $PYC scripts/gen.py --prompts data/prompts/train.jsonl --out data/gen/train.jsonl --np 16 --max-sec $rem --tag np16bs
srv_stop; echo "w3 end t=$(el)"
