#!/usr/bin/env bash
# MTP-FT2 finish: requant R2A final, eval window, sim, shard copy + patch + sha256, llama.cpp probes
set -u
cd $HOME/draft-train
until grep -q "chain_r2a end" res/chain_r2a.out 2>/dev/null; do sleep 30; done
S=$HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
[ -f runs/R2A_full/final.pt ] || { echo "no final"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=56G nice ./venv/bin/python tools/mtp_requant.py runs/R2A_full/final.pt $S --deq-out mtp/R2A_rq.pt > res/requant_R2A.log 2>&1
echo "requant rc=$?"
bash scripts/gpuwin.sh me2fin scripts/wmeval2.sh r2 R2Asub=mtp/R2A_rq.pt@data/sub64k_p1.i32 R2Afull=mtp/R2A_rq.pt > res/me2fin.out 2>&1
tail -2 res/me2fin.out
for n in R2Asub R2Afull; do for s in dev code; do
  ./venv/bin/python tools/mtp_sim.py res/me2_r2_${n}_$s $( [ $s = dev ] && echo feats/mtp_dev240/index.jsonl || echo feats/mtp_train_p1/index.jsonl ) data/meta_p1.jsonl > /dev/null
done; done
mkdir -p $HOME/models/mtp-ft2
cp $S $HOME/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
ln -sf $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf $HOME/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
systemd-run --user --scope -q -p MemoryMax=56G nice ./venv/bin/python tools/mtp_requant.py runs/R2A_full/final.pt $S --deq-out mtp/R2A_rq_b.pt \
  --patch $HOME/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf > res/patch_R2A.log 2>&1
tail -2 res/patch_R2A.log
rm -f mtp/R2A_rq_b.pt
sha256sum $HOME/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf > res/mtpft2_shard1.sha256
bash scripts/gpuwin.sh mprobe2 scripts/wmprobe2.sh > res/mprobe2.out 2>&1
tail -2 res/mprobe2.out
echo "chain_r2final end"
