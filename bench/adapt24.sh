#!/usr/bin/env bash
# 24 条提示（bench/prompts/adapt_{code,prose,zh}.txt，每类 8 条）的 GPU 循环吞吐：每类按总 token / 总时间汇总，
# 并统计 GPU == GREEDY 条数。默认自适应深度（≤ 3，阈值用引擎默认值）；Q4D_ADAPT=0 加深度参数可测固定深度。
# 用法（服务器 ~/work/qwen4 下）：bench/adapt24.sh [深度，默认 3] [q4d_spec]
set -u
d=${1:-5}; BIN=${2:-engine/build/q4d_spec}
M=${M:-~/models/mtp-newft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
for cls in code prose zh; do
  tok=0; t=0; ok=0; n=0
  while IFS= read -r p; do
    [ -z "$p" ] && continue
    r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env ${Q4D_ADAPT:+Q4D_ADAPT=$Q4D_ADAPT} \
        Q4D_SUBVOCAB=${Q4D_SUBVOCAB:-engine/data/sub64k_p1.i32} timeout 400 "$BIN" $M 256 $d "$p" 2>&1)
    l=$(echo "$r" | grep '^gpu loop')
    tok=$((tok + $(echo "$l" | awk '{print $4}')))
    t=$(python3 -c "print($t + $(echo "$l" | awk '{print $7}'))")
    echo "$r" | grep -q '(GPU == GREEDY)' && ok=$((ok+1)); n=$((n+1))
  done < bench/prompts/adapt_$cls.txt
  echo "$cls | $(python3 -c "print(f'{$tok/$t:.1f}')") tok/s | $tok tokens in $(python3 -c "print(f'{$t:.3f}')") s | GPU == GREEDY $ok/$n"
done
