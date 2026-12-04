#!/usr/bin/env bash
# GPU window 1: baseline reproduction (probe), negative control, repro-set feature export + tap checks.
set -u
cd $HOME/draft-train
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
D=$HOME/models/draft/Qwen4-35B-A3B-Dflash2-bf16.gguf
P=$HOME/draft-study/probe/spec_probe_tap
PY=$HOME/draft-study/venv/bin/python
COMMON="-m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU"
PROMPTS=$HOME/draft-study/prompts.jsonl
ts() { date +%s.%N; }
echo "w1 start $(ts)"
t=$(ts); QWEN4_TAP=mixed PROBE_OUT=res/base_df2_mixed_n7.jsonl $P $COMMON -c 8192 -b 2048 -ub 512 -np 1 --temp 0 --top-k 1 -n 256 --file $PROMPTS -md $D --spec-type draft-dflash2 --spec-draft-n-max 7 > res/base_df2_mixed_n7.log 2>&1; echo "probe_mixed rc=$? dt=$(echo "$(ts)-$t"|bc)"
t=$(ts); PROBE_OUT=res/base_df2_stock_n7.jsonl $P $COMMON -c 8192 -b 2048 -ub 512 -np 1 --temp 0 --top-k 1 -n 256 --file $PROMPTS -md $D --spec-type draft-dflash2 --spec-draft-n-max 7 > res/base_df2_stock_n7.log 2>&1; echo "probe_stock rc=$? dt=$(echo "$(ts)-$t"|bc)"
t=$(ts); PROBE_OUT=res/base_mtp_d4.jsonl $P $COMMON -c 8192 -b 2048 -ub 512 -np 1 --temp 0 --top-k 1 -n 256 --file $PROMPTS --spec-type draft-mtp --spec-draft-n-max 4 > res/base_mtp_d4.log 2>&1; echo "probe_mtp rc=$? dt=$(echo "$(ts)-$t"|bc)"
$PY scripts/probe2seq.py res/base_df2_mixed_n7.jsonl $PROMPTS data/repro.jsonl
X=tools/feat_export
EXA="$COMMON -c 4096 -b 2048 -ub 512"
mkdir -p feats/repro_mixed feats/repro_sweep feats/repro_stock
t=$(ts); QWEN4_TAP=mixed EXP_IN=data/repro.jsonl EXP_OUT=feats/repro_mixed EXP_ARGMAX=1 $X $EXA > res/exp_repro_mixed.log 2>&1; echo "exp_mixed rc=$? dt=$(echo "$(ts)-$t"|bc)"; tail -1 res/exp_repro_mixed.log
t=$(ts); QWEN4_TAP=mixed EXP_IN=data/repro.jsonl EXP_OUT=feats/repro_sweep EXP_LAYERS=19,20,21,23,24,25,27,28,29,31,32,33,35,36,37 $X $EXA > res/exp_repro_sweep.log 2>&1; echo "exp_sweep rc=$? dt=$(echo "$(ts)-$t"|bc)"; tail -1 res/exp_repro_sweep.log
t=$(ts); EXP_IN=data/repro.jsonl EXP_OUT=feats/repro_stock $X $EXA > res/exp_repro_stock.log 2>&1; echo "exp_stock rc=$? dt=$(echo "$(ts)-$t"|bc)"; tail -1 res/exp_repro_stock.log
mkdir -p feats/chk
t=$(ts); QWEN4_TAP=mixed EXP_IN=data/repro.jsonl EXP_OUT=feats/chk EXP_CB=1 EXP_ARGMAX=1 EXP_MODE=decode EXP_STEP=1 EXP_START=0 EXP_END=2 $X $EXA > res/chk_dec1.log 2>&1; echo "chk_dec1 rc=$? dt=$(echo "$(ts)-$t"|bc)"; tail -1 res/chk_dec1.log
t=$(ts); QWEN4_TAP=mixed EXP_IN=data/repro.jsonl EXP_OUT=feats/chk EXP_ARGMAX=1 EXP_MODE=decode EXP_STEP=4 EXP_START=8 EXP_END=10 $X $EXA > res/chk_dec4.log 2>&1; echo "chk_dec4 rc=$? dt=$(echo "$(ts)-$t"|bc)"; tail -1 res/chk_dec4.log
echo "w1 end $(ts)"
