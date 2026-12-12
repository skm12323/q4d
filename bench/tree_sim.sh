#!/usr/bin/env bash
# #2 树形验证 阶段 0：只统计、不改输出（Q4D_TREE_SIM）。每类负载跑一遍，逐轮记录 + 计时日志存到 <输出目录>，
# 最后用 tools/tree_sim.py 汇总"每轮 token 数：现在 vs 理论树形"和扣除多验证行成本后的净收益。
# 负载：原 24 条（bench/prompts/adapt_{code,prose,zh}.txt，256 token）+ 智能体（<提示目录>/agent_{edit,quote,multi}_*.txt，1024 token）。
# 用法（服务器 ~/work/qwen4 下，构建目录照常）：bench/tree_sim.sh [输出目录=/tmp/tree_sim] [智能体提示目录=/tmp/agentp] [q4d_spec]
#   只跑一部分：SETS="adapt" 或 SETS="agent"；深度 DEPTH（默认 5，与 adapt24 / agent24 相同）。
set -u
OUT=${1:-/tmp/tree_sim}; ADIR=${2:-/tmp/agentp}; BIN=${3:-engine/build/q4d_spec}
M=${M:-~/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
D=${DEPTH:-5}
mkdir -p "$OUT"
run_one() {   # $1 名字 $2 token 数 $3 提示（或 @文件）
  rm -f "$OUT/$1.sim" "$OUT/$1.log"
  r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_SUBVOCAB=${Q4D_SUBVOCAB:-engine/data/sub64k_p1.i32} \
      Q4D_TREE_SIM="$OUT/$1.sim" Q4D_SPEC_LOG="$OUT/$1.log" timeout 600 "$BIN" $M "$2" $D "$3" 2>&1)
  echo "$r" > "$OUT/$1.out"
  echo "$1 | $(echo "$r" | grep -o '^gpu loop.*tok/s' | grep -o '[0-9.]* tok/s') | $(echo "$r" | grep -o '(GPU == GREEDY)\|(MISMATCH)' | tail -1)"
}
for s in ${SETS:-adapt agent}; do
  if [ "$s" = adapt ]; then
    for cls in code prose zh; do
      i=0
      while IFS= read -r p; do
        [ -z "$p" ] && continue
        run_one "${cls}_$i" 256 "$p"; i=$((i+1))
      done < bench/prompts/adapt_$cls.txt
    done
  else
    for cls in edit quote multi; do
      for f in "$ADIR"/agent_${cls}_*.txt; do
        [ -e "$f" ] || { echo "no prompts in $ADIR (bench/make_agent_prompts.py)"; break; }
        run_one "$(basename "$f" .txt)" 1024 "@$f"
      done
    done
  fi
done
python3 tools/tree_sim.py "$OUT" ${TREE_SIM_ARGS:-}
