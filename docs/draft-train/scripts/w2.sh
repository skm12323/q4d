#!/usr/bin/env bash
# window 2: decode-like feature export of the repro set (step 8 / step 1) + replay, then generation np=1/4/8 bench
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PY=./venv/bin/python; PYC=$HOME/draft-study/venv/bin/python
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
EXA="-m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 4096 -b 2048 -ub 512"
for st in 8 1; do
  mkdir -p feats/repro_step$st; rm -f feats/repro_step$st/*
  QWEN4_TAP=mixed EXP_IN=data/repro.jsonl EXP_OUT=feats/repro_step$st EXP_MODE=decode EXP_WRITE=1 EXP_STEP=$st EXP_ARGMAX=1 tools/feat_export $EXA > res/exp_repro_step$st.log 2>&1
  echo "step$st export rc=$? t=$(el)"; tail -1 res/exp_repro_step$st.log | cut -c1-400
done
for st in 8 1; do
  $PY tools/replay.py --cats data/repro.jsonl --feats feats/repro_step$st --out res/rp_orig_step$st > /dev/null 2>&1; echo "replay step$st rc=$? t=$(el)"
done
. scripts/srv.sh
mkdir -p data/gen
for np in 1 4 8; do
  case $np in 1) off=0; lim=6; c=4096;; 4) off=6; lim=16; c=8192;; 8) off=22; lim=32; c=16384;; esac
  srv_start $np $c res/srv_np$np.log || { echo "server np=$np failed"; continue; }
  echo "server np=$np up t=$(el)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  $PYC scripts/gen.py --prompts data/prompts/dev.jsonl --out data/gen/dev.jsonl --np $np --offset $off --limit $lim --tag bench_np$np
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  if [ $np = 8 ]; then
    rem=$(( 690 - $(el) )); [ $rem -gt 30 ] && $PYC scripts/gen.py --prompts data/prompts/dev.jsonl --out data/gen/dev.jsonl --np 8 --max-sec $rem --tag np8
    rem=$(( 690 - $(el) )); [ $rem -gt 30 ] && $PYC scripts/gen.py --prompts data/prompts/train.jsonl --out data/gen/train.jsonl --np 8 --max-sec $rem --tag np8
  fi
  srv_stop; echo "server np=$np stopped t=$(el)"
done
echo "w2 end t=$(el)"
