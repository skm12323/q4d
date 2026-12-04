#!/usr/bin/env bash
# window 4: category top-up generation (np32 -bs bench), then teacher-forced feature export (prefill + argmax) of train/dev
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PYC=$HOME/draft-study/venv/bin/python
. scripts/srv.sh
srv_start 32 65536 res/srv_w4_np32bs.log -bs && echo "np32 -bs up t=$(el)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
$PYC scripts/gen.py --prompts data/prompts/topup.jsonl --out data/gen/topup.jsonl --np 32 --max-sec 200 --tag np32bs
srv_stop; echo "gen done t=$(el)"
cat data/gen/train.jsonl data/gen/topup.jsonl > data/export_train.jsonl
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
EXA="-m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 2048 -b 2048 -ub 512"
mkdir -p feats/dev feats/train
QWEN4_TAP=mixed EXP_IN=data/gen/dev.jsonl EXP_OUT=feats/dev EXP_ARGMAX=1 tools/feat_export $EXA > res/exp_dev.log 2>&1
echo "dev export rc=$? t=$(el)"; tail -1 res/exp_dev.log
rem=$(( 720 - $(el) ))
QWEN4_TAP=mixed EXP_IN=data/export_train.jsonl EXP_OUT=feats/train EXP_ARGMAX=1 EXP_MAX_SEC=$rem tools/feat_export $EXA > res/exp_train.log 2>&1
echo "train export rc=$? t=$(el)"; tail -1 res/exp_train.log
echo "w4 end t=$(el)"
