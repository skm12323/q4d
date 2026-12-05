#!/usr/bin/env bash
# after run M2: requantize its final weights (CPU), then the final evaluation window
set -u
cd $HOME/draft-train
until grep -q "chain_m3 end" res/chain_m3b.out 2>/dev/null; do sleep 20; done
S=$HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
if [ -f runs/M2_lr1e4/final.pt ]; then
  systemd-run --user --scope -q -p MemoryMax=56G nice ./venv/bin/python tools/mtp_requant.py runs/M2_lr1e4/final.pt $S --deq-out mtp/M2_final_rq.pt > res/requant_M2.log 2>&1
  M2="M2bf16=runs/M2_lr1e4/final.pt KL=runs/M2_lr1e4/final.pt:M2q5=mtp/M2_final_rq.pt"
else M2=""; fi
bash scripts/gpuwin.sh mfin scripts/wmeval.sh fin origq5=mtp/mtp_q4.pt origbf16=mtp/mtp_bf16.pt M1bf16=runs/M1_lr5e5/final.pt \
  KL=runs/M1_lr5e5/final.pt:M1q5=mtp/M1_final_rq.pt $M2 > res/mfin.out 2>&1
tail -3 res/mfin.out
echo "chain_m4 end"
