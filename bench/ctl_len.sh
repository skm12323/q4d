#!/usr/bin/env bash
# 同内容不同长度对照：对 make_ctl_prompts.py 生成的每个提示跑 q4d_spec（最大深度默认 5），保存完整日志，
# 汇总：主机投机循环（固定深度 3）每轮接受数、GPU 循环（自适应）每轮 token 数与速度、GPU == GREEDY。
# 用法：bench/ctl_len.sh [提示目录] [日志目录]
set -u
DIR=${1:-/tmp/ctlp}; LOG=${2:-/tmp/ctl_logs}; mkdir -p $LOG
M=${M:-~/models/mtp-newft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
for name in code prose zh; do
  for k in 2 8 32 64 96; do
    f=$DIR/ctl_${name}_${k}k.txt; o=$LOG/ctl_${name}_${k}k.log
    flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_SUBVOCAB=engine/data/sub64k_p1.i32 \
      timeout 900 engine/build/q4d_spec $M 256 ${DEPTH:-5} "@$f" > $o 2>&1
    n=$(grep -o 'prompt [0-9]* tokens' $o | grep -o '[0-9]*')
    a=$(grep -o 'accepted/cycle [0-9.]*' $o | grep -o '[0-9.]*$')
    g=$(grep '^gpu loop' $o | grep -o '[0-9.]* tok/s')
    gt=$(grep '^gpu loop' $o | grep -o 'tokens/cycle [0-9.]*' | grep -o '[0-9.]*$')
    ok=$(grep -o '(GPU == GREEDY)\|MISMATCH' $o | head -1)
    echo "ctl_${name}_${k}k | N=$n | host d3 acc/cyc $a | gpu tok/cyc $gt | gpu $g | $ok"
  done
done
