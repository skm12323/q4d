#!/usr/bin/env bash
# 长上下文：每个提示文件跑 q4d_spec（最大深度默认 5，自适应），报提示长度、引擎 T=1 与 GPU 循环速度、
# 投机 == 贪心、引擎 == llama.cpp 贪心（Q4D_LLAMA_REF=1）。用法：bench/long_ctx.sh <提示目录> [文件名通配]
set -u
DIR=${1:-/tmp/longp}; PAT=${2:-*}
M=${M:-~/models/mtp-newft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
for f in $DIR/$PAT.txt; do
  r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_LLAMA_REF=1 Q4D_SUBVOCAB=engine/data/sub64k_p1.i32 \
      timeout 900 engine/build/q4d_spec $M 256 ${DEPTH:-5} "@$f" 2>&1)
  n=$(echo "$r" | grep -o 'prompt [0-9]* tokens' | grep -o '[0-9]*')
  t1=$(echo "$r" | grep -o '^reference: .*tok/s' | grep -o '[0-9.]* tok/s')
  g=$(echo "$r" | grep -o '^gpu loop.*tok/s' | grep -o '[0-9.]* tok/s')
  echo "$(basename $f .txt) | N=$n | T1 $t1 | gpu $g | $(echo "$r" | grep -o '(GPU == GREEDY)\|gpu identical.*MISMATCH)') | $(echo "$r" | grep -o '(ENGINE == LLAMA)\|identical prefix [0-9]* / [0-9]* (ENGINE != LLAMA)')"
  echo "$r" | grep -E "first diff|rror|abort|too long" | head -3
done
