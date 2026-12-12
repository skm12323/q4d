#!/usr/bin/env bash
# 两个 q4d_spec 二进制的固定窗口验证对比（Q4D_VERIFY_BENCH=30，代码提示 + agent_edit_0，各交替两遍）+ 先对 B 做 Q4D_VERIFY_CHECK。
# 用法：scripts/server/vbench_h2h.sh <q4d_spec A> <q4d_spec B> [输出文件]
cd ~/work/qwen4
A=${1:?binary A}; B=${2:?binary B}; O=${3:-/tmp/t_h2h.out}
M=~/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
C="Write a Python function that parses an ISO-8601 duration string like P3DT4H5M into total seconds. Include docstring and handle invalid input with ValueError. Output only the code."
R="flock $HOME/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env"
: > $O
$R Q4D_VERIFY_CHECK=1 $B $M 64 5 @/tmp/agentp/agent_quote_0.txt 2>&1 | grep -E "^verify" | tail -1 >> $O
for P in "$C" "@/tmp/agentp/agent_edit_0.txt"; do echo "prompt ${P:0:30}" >> $O
for i in 1 2; do for bin in $A $B; do echo "$bin" | cut -d/ -f5 >> $O; $R Q4D_VERIFY_BENCH=30 $bin $M 64 5 "$P" 2>&1 | grep verify_bench | awk '{printf "%s:%s ",$3,$5} END{print ""}' >> $O; done; done; done
echo done >> $O
