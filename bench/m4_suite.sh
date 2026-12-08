#!/usr/bin/env bash
# M4 回归套件：q4d_spec 在 d=1..3 × {code, prose, zh} 上的 GPU 循环吞吐、验证/提交中位时间、逐位一致性。
# 用法（服务器 ~/work/qwen4 下）：bench/m4_suite.sh [q4d_spec 路径] [深度列表]；额外环境变量直接透传。
# Q4D_SUITE_LOG_DIR 指定目录时，保留每条提示的逐轮日志供 A/B 对拍。
set -u
BIN=${1:-engine/build/q4d_spec}
DEPTHS=${2:-"1 2 3"}
M=${M:-~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
SUB=${Q4D_SUBVOCAB:-engine/data/sub64k_p1.i32}
C="Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M' into total seconds. Include docstring and handle invalid input with ValueError. Output only the code."
P="Write a calm, descriptive paragraph about a harbour town at dusk: the light on the water, the boats coming in, and the sounds of the evening. About 250 words."
Z="用三段话介绍一下江南水乡的春天。"
LOG_DIR=${Q4D_SUITE_LOG_DIR:-}
if [ -n "$LOG_DIR" ]; then mkdir -p -- "$LOG_DIR" || exit 1; fi
LOG=$(mktemp)
for d in $DEPTHS; do for name in code prose zh; do
  case $name in code) p="$C";; prose) p="$P";; zh) p="$Z";; esac
  rm -f "$LOG"
  dd=$d; ad="Q4D_ADAPT=0"   # 数字深度 = 固定深度
  [ "$d" = "A" ] && { dd=3; ad="Q4D_ADAPT=${ADAPT:-0.65,0.5}"; }   # A = 自适应深度（最大 3）
  r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env $ad Q4D_SUBVOCAB=$SUB Q4D_SPEC_LOG=$LOG \
      timeout 400 "$BIN" $M 256 $dd "$p" 2>&1)
  if [ -n "$LOG_DIR" ] && [ -f "$LOG" ]; then cp -- "$LOG" "$LOG_DIR/$d-$name.log"; fi
  v=$(python3 -c "
import statistics as S,sys; rows=[l.split() for l in open(sys.argv[1])]; rows=rows[len(rows)//2:]
f=lambda k:int(S.median(float(r[r.index(k)+1]) for r in rows))
print(f('verify_us'), f('commit_us'), f('draft_us'), f('catchup_us'))" "$LOG" 2>/dev/null)
  gpu=$(echo "$r" | grep '^gpu loop')
  echo "d$d $name | gpu $(echo "$gpu" | grep -o '[0-9.]* tok/s') | tok/cyc $(echo "$gpu" | grep -o 'tokens/cycle [0-9.]*' | grep -o '[0-9.]*$') | verify/commit/draft/catchup_us $v |" \
       "$(echo "$r" | grep -o '(GPU == GREEDY)\|gpu identical.*MISMATCH)') $(echo "$r" | grep -o '(SPEC == GREEDY)\|(MISMATCH)' | head -1)"
done; done
rm -f "$LOG"
