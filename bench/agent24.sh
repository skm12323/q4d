#!/usr/bin/env bash
# 编码智能体基准（bench/make_agent_prompts.py 生成的 agent_{edit,quote,multi}_*.txt）：每条跑 q4d_spec（自适应 ≤ 3，GPU 循环），
# 每类按总 token / 总时间汇总；同时保存 token 转储（Q4D_DUMP_TOKENS）与逐轮日志（Q4D_SPEC_LOG），供 tools/lookup_replay.py 回放。
# 用法（服务器 ~/work/qwen4 下）：bench/agent24.sh <提示目录> <输出目录> [n_gen=1024] [q4d_spec]
set -u
DIR=${1:-/tmp/agentp}; OUT=${2:-/tmp/agent_out}; N=${3:-1024}; BIN=${4:-engine/build/q4d_spec}
M=${M:-~/models/mtp-newft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
mkdir -p "$OUT"
for cls in ${CLASSES:-edit quote multi}; do
  tok=0; t=0; ok=0; n=0
  for f in "$DIR"/agent_${cls}_*.txt; do
    b=$(basename "$f" .txt)
    rm -f "$OUT/$b.log"
    r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_SUBVOCAB=${Q4D_SUBVOCAB:-engine/data/sub64k_p1.i32} \
        Q4D_DUMP_TOKENS="$OUT/$b.tok" Q4D_SPEC_LOG="$OUT/$b.log" timeout 600 "$BIN" $M $N ${DEPTH:-5} "@$f" 2>&1)
    echo "$r" > "$OUT/$b.out"
    l=$(echo "$r" | grep '^gpu loop')
    [ -z "$l" ] && { echo "$b: no gpu loop line"; continue; }
    tok=$((tok + $(echo "$l" | awk '{print $4}')))
    t=$(python3 -c "print($t + $(echo "$l" | awk '{print $7}'))")
    echo "$r" | grep -q '(GPU == GREEDY)' && ok=$((ok+1)); n=$((n+1))
  done
  echo "$cls | $(python3 -c "print(f'{$tok/$t:.1f}')") tok/s | $tok tokens in $(python3 -c "print(f'{$t:.3f}')") s | GPU == GREEDY $ok/$n"
done
