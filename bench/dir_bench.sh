#!/usr/bin/env bash
# 一个目录里的提示文件（<类别>_<编号>.txt，每个文件一条提示），每类按总 token / 总时间汇总 + GPU == GREEDY 条数。
# 用法：bench/dir_bench.sh <提示目录> [n_gen=256] [q4d_spec] [MTP 深度=5]；Q4D_THINK=1 开思考模式；M 指定模型分片
set -u
DIR=$1; N=${2:-256}; BIN=${3:-engine/build/q4d_spec}; D=${4:-5}
M=${M:-~/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
for cls in $(ls $DIR | sed 's/_[0-9]*\.txt$//' | sort -u); do
  tok=0; t=0; ok=0; n=0
  for f in $DIR/${cls}_*.txt; do
    r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env ${Q4D_THINK:+Q4D_THINK=$Q4D_THINK} \
        Q4D_SUBVOCAB=${Q4D_SUBVOCAB:-engine/data/sub64k_p1.i32} timeout 600 "$BIN" $M $N $D "@$f" 2>&1)
    l=$(echo "$r" | grep '^gpu loop')
    [ -z "$l" ] && { echo "$f: no gpu loop line" >&2; continue; }
    tok=$((tok + $(echo "$l" | awk '{print $4}')))
    t=$(python3 -c "print($t + $(echo "$l" | awk '{print $7}'))")
    echo "$r" | grep -q '(GPU == GREEDY)' && ok=$((ok+1)); n=$((n+1))
  done
  echo "$cls | $(python3 -c "print(f'{$tok/max($t,1e-9):.1f}')") tok/s | $tok tokens in $(python3 -c "print(f'{$t:.3f}')") s | GPU == GREEDY $ok/$n"
done
