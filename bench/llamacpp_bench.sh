#!/usr/bin/env bash
# llama.cpp 基线（与 Unsloth 文档同口径）：llama-bench tg128 / pp4096，engram 放 CPU，fa on，全部层上 GPU。
# 用法: bench/llamacpp_bench.sh <quant_dir_name>   例: UD-IQ3_XXS
set -euo pipefail
Q="${1:-UD-Q4_K_XL}"
M=$(ls "$HOME/models/Qwen4-35B-A3B-GGUF/$Q/"*00001-of-00002.gguf)
BIN="$HOME/src/llama.cpp/build/bin"
OUT="$(dirname "$0")/results/$(date +%F)-llamacpp-$Q"
mkdir -p "$OUT"
{
  echo "# $(date -Is) llama.cpp $(git -C "$HOME/src/llama.cpp" rev-parse --short HEAD) $Q"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader
  echo "memory.max=$(cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.max)"
} > "$OUT/env.txt"
"$BIN/llama-bench" -m "$M" -fa 1 -ngl 999 -ot per_layer_token_embd=CPU -p 0 -n 128 -r 5 -o md | tee "$OUT/tg128.md"
"$BIN/llama-bench" -m "$M" -fa 1 -ngl 999 -ot per_layer_token_embd=CPU -p 4096 -n 0 -r 3 -o md | tee "$OUT/pp4096.md"
