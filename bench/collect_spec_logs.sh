#!/usr/bin/env bash
# 对 bench/prompts/adapt_{code,prose,zh}.txt 的每条提示跑 q4d_spec（固定深度 d），把 Q4D_SPEC_LOG 存到 <outdir>/<类>_<i>.txt。
# 用法：bench/collect_spec_logs.sh <d> <outdir> [q4d_spec] [token 数]；默认固定深度（Q4D_ADAPT=0），自适应需显式设 Q4D_ADAPT=td,tv
set -u
d=${1:-3}; out=${2:-/tmp/adl}; BIN=${3:-engine/build/q4d_spec}; N=${4:-256}
M=${M:-~/models/mtp-ft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
mkdir -p "$out"
for cls in code prose zh; do
  i=0
  while IFS= read -r p; do
    [ -z "$p" ] && continue
    rm -f "$out/${cls}_$i.txt"
    r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_ADAPT=${Q4D_ADAPT:-0} Q4D_SUBVOCAB=${Q4D_SUBVOCAB:-engine/data/sub64k_p1.i32} \
        Q4D_SPEC_LOG="$out/${cls}_$i.txt" timeout 400 "$BIN" $M $N $d "$p" 2>&1)
    echo "$cls $i | $(echo "$r" | grep -o '^gpu loop.*tok/s' | grep -o '[0-9.]* tok/s') | $(echo "$r" | grep -o '(GPU == GREEDY)\|MISMATCH' | head -1)"
    i=$((i+1))
  done < bench/prompts/adapt_$cls.txt
done
