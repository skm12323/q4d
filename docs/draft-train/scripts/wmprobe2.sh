#!/usr/bin/env bash
# llama.cpp end-to-end check: draft-mtp d=3 and d=5 on the repro prompts, round-1 GGUF (M2, engine default) vs round-2 GGUF
set -u
cd $HOME/draft-train
SC="systemd-run --user --scope -q -p MemoryMax=56G"
P=$HOME/draft-study/probe/spec_probe_tap
for v in m2 ft2; do
  M=$HOME/models/mtp-$( [ $v = m2 ] && echo ft || echo ft2 )/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
  for d in 3 5; do
    PROBE_OUT=res/probe2_${v}_d$d.jsonl $SC $P -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 8192 -b 2048 -ub 512 -np 1 \
      --temp 0 --top-k 1 -n 256 --file $HOME/draft-study/prompts.jsonl --spec-type draft-mtp --spec-draft-n-max $d > res/probe2_${v}_d$d.log 2>&1
    echo "probe $v d$d rc=$?"
  done
done
echo "wmprobe2 end"
