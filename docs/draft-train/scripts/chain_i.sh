#!/usr/bin/env bash
# P1 retry (the one allowed by plan §7): lr 1e-4 (second planned LR), selector codebooks unfrozen (--mode all),
# CE weight concentrated on draft positions 1-4 (gate is on n=3/4); everything else as P1H. Then final eval window.
set -u
cd $HOME/draft-train
export MODE=all EXTRA="--w-pos 1,1,1,1,0.25,0.25,0.25"
for w in 1 2 3 4; do
  [ -f runs/P1I_lr1e4_all/final.safetensors ] && break
  bash scripts/gpuwin.sh t_P1I_$w scripts/wtrain.sh P1I_lr1e4_all 1e-4 720 > res/t_P1I_$w.out 2>&1
  tail -3 res/t_P1I_$w.out
  grep -q "rc=0" res/t_P1I_$w.out || { echo "train I window $w failed"; break; }
done
O=""
bash scripts/gpuwin.sh p1fin scripts/wfinal.sh p1 orig= H=runs/P1H_lr5e5/final.safetensors I=runs/P1I_lr1e4_all/final.safetensors > res/p1fin.out 2>&1
tail -2 res/p1fin.out
echo "chain_i end"
