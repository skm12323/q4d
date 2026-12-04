#!/usr/bin/env bash
# usage: run_probe.sh <tag> <quant> <n_predict> <extra args...>
set -u
TAG=$1; Q=$2; N=$3; shift 3
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/$Q/*00001-of-00002.gguf)
cd $HOME/draft-study
PROBE_OUT=res/$TAG.jsonl flock $HOME/gpu.lock ${PROBE_BIN:-./probe/spec_probe} -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU \
  -c 8192 -b 2048 -ub 512 -np 1 --temp 0 --top-k 1 -n $N --file ${PROMPTS:-prompts.jsonl} "$@" > res/$TAG.log 2>&1
echo "exit $?" >> res/$TAG.log
