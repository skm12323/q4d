#!/usr/bin/env bash
# 服务器测试工具（原在 ~/attempt_test.sh；12-12 收进仓库）。
# usage: attempt_test.sh <branch> <out> "name:ENV" ...  — build branch in ~/work/qa-<branch>, verify check + per-T bench + agent/adapt
BR=$1; O=$2; shift 2
W=~/work/qa-${BR//\//_}
cd ~/work/qwen4 && git fetch -q -f origin "$BR:$BR" || { mkdir -p $O; echo FETCH_FAIL > $O/DONE; exit 1; }
if [ ! -d $W ]; then git -C ~/work/qwen4 worktree add -q --detach $W $BR || { mkdir -p $O; echo WT_FAIL > $O/DONE; exit 1; }; fi
cd $W || exit 1; git checkout -q --detach $(git -C ~/work/qwen4 rev-parse $BR) || exit 1
rm -rf $O; mkdir -p $O; git log --oneline -1 > $O/commit.txt
mkdir -p engine/data; cp -n ~/work/qwen4/engine/data/sub64k_p1.i32 engine/data/ 2>/dev/null
[ -f engine/build/build.ninja ] || cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/home/ubuntu/src/llama.cpp -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc > $O/cmake.log 2>&1
cmake --build engine/build -j 10 --target q4d_spec > $O/build.log 2>&1 || { echo BUILD_FAIL > $O/DONE; exit 1; }
M=~/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
P=${P:-/tmp/agentp/agent_edit_0.txt}
for cfg in "$@"; do
  n=${cfg%%:*}; e=${cfg#*:}
  flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env $e Q4D_VERIFY_CHECK=1 timeout 900 engine/build/q4d_spec $M 64 3 "@$P" > $O/chk_$n.log 2>&1
  flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env $e Q4D_VERIFY_BENCH=40 timeout 900 engine/build/q4d_spec $M 64 3 "@$P" > $O/vb_$n.log 2>&1
  echo "== $n ($e): $(grep -o 'verify T=1..13.*\|verify differs.*\|after commit.*' $O/chk_$n.log | head -1)" >> $O/sum.txt
  grep verify_bench $O/vb_$n.log | awk '{printf "T%s=%s ", $3, $5} END {print ""}' >> $O/sum.txt
done
if [ -n "${E2E:-}" ]; then
  CLASSES="edit quote multi" bash ~/work/qwen4/bench/agent24.sh /tmp/agentp $O/agent 1024 $W/engine/build/q4d_spec > $O/agent.txt 2>&1
  bash ~/work/qwen4/bench/adapt24.sh 5 $W/engine/build/q4d_spec > $O/adapt.txt 2>&1
fi
echo DONE > $O/DONE
