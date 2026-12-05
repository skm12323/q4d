#!/usr/bin/env bash
# MTP-FT window 1: h_nextn export of the repro set (from the llama.cpp MTP probe base_mtp_d4) + alignment of the
# PyTorch MTP (dequantized deployed weights) with the llama.cpp MTP drafts at the same anchors; BF16 weights too.
set -u
cd $HOME/draft-train
SC="systemd-run --user --scope -q -p MemoryMax=56G"
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
mkdir -p feats/mtp_repro; rm -f feats/mtp_repro/*
EXP_NEXTN=1 EXP_IN=data/repro_mtp.jsonl EXP_OUT=feats/mtp_repro $SC tools/nextn_export -m $M -fa on -ngl 999 \
  -ot per_layer_token_embd=CPU -c 2048 -b 2048 -ub 512 > res/exp_mtp_repro.log 2>&1
echo "export rc=$? t=$(el)"; tail -1 res/exp_mtp_repro.log | cut -c1-200
for w in q4 bf16; do
  $SC ./venv/bin/python tools/mtp_eval.py --feats feats/mtp_repro --weights mtp/mtp_$w.pt --nd 4 --cats data/repro_mtp.jsonl \
    --probe res/base_mtp_d4.jsonl --out res/mtp_repro_$w > res/mtp_repro_$w.log 2>&1
  echo "eval $w rc=$? t=$(el)"; tail -8 res/mtp_repro_$w.log | cut -c1-300
done
echo "wm1 end t=$(el)"
