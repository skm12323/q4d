#!/usr/bin/env bash
# llama.cpp end-to-end check of the delivered GGUF: draft-mtp (d=3) probe on the repro prompts, original vs patched shard
set -u
cd $HOME/draft-train
SC="systemd-run --user --scope -q -p MemoryMax=56G"
P=$HOME/draft-study/probe/spec_probe_tap
for v in orig ft; do
  case $v in orig) M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf);; ft) M=$HOME/models/mtp-ft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf;; esac
  PROBE_OUT=res/probe_mtp_${v}_d3.jsonl $SC $P -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 8192 -b 2048 -ub 512 -np 1 \
    --temp 0 --top-k 1 -n 256 --file $HOME/draft-study/prompts.jsonl --spec-type draft-mtp --spec-draft-n-max 3 > res/probe_mtp_${v}_d3.log 2>&1
  echo "probe $v rc=$?"
done
echo "wmprobe end"
