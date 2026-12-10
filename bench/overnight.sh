#!/usr/bin/env bash
# 夜间长测：我们的各个版本 × 各类内容 × 上下文长度，外加 llama.cpp 基线。结果写到 ~/logs/overnight/，结束时拷进 bench/results 并备份。
# 用法（服务器）：nohup bash bench/overnight.sh [等待的日志文件] &   —— 先等该日志出现 DONE 再开始（避免与在跑的测试抢 GPU）
set -u
WAIT=${1:-}
[ -n "$WAIT" ] && until grep -q DONE "$WAIT" 2>/dev/null; do sleep 60; done
R=~/work/qwen4; O=~/logs/overnight; mkdir -p $O
export M=$HOME/models/mtp-newft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
cd $R
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/progress.log; }

# 提示集
python3 bench/make_long_prompts.py /tmp/longp > /dev/null 2>&1
python3 bench/make_xl_prompts.py /tmp/xlp > /dev/null 2>&1
python3 bench/make_ctl_prompts.py /tmp/ctlp > /dev/null 2>&1
[ -d /tmp/agentp ] || python3 bench/make_agent_prompts.py /tmp/agentp > /dev/null 2>&1

# 长上下文：不带 llama.cpp 参考（省时间），记录 T1 / GPU 循环与一致性
long_ctx_nr() {  # bin tag
  local BIN=$1 TAG=$2
  for f in /tmp/longp/*.txt /tmp/xlp/*.txt; do
    r=$(flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_SUBVOCAB=engine/data/sub64k_p1.i32 \
        timeout 900 $BIN $M 256 3 "@$f" 2>&1)
    n=$(echo "$r" | grep -o 'prompt [0-9]* tokens' | grep -o '[0-9]*')
    g=$(echo "$r" | grep '^gpu loop' | grep -o '[0-9.]* tok/s')
    t1=$(echo "$r" | grep '^reference' | grep -o '[0-9.]* tok/s')
    echo "$TAG $(basename $f .txt) | N=$n | T1 $t1 | gpu $g | $(echo "$r" | grep -o '(GPU == GREEDY)\|MISMATCH)' | head -1)"
  done
}
ours() {  # tag bin [env...]
  local TAG=$1 BIN=$2; shift 2
  log "ours $TAG start"
  ( export "$@" 2>/dev/null
    echo "== $TAG adapt24";   bash bench/adapt24.sh 3 $BIN
    echo "== $TAG agent24";   bash bench/agent24.sh /tmp/agentp /tmp/ov_agent_$TAG 1024 $BIN
    echo "== $TAG long";      long_ctx_nr $BIN $TAG
  ) > $O/ours_$TAG.log 2>&1
  log "ours $TAG done"
}

# 1) 当前主线（查找草稿 + 深验证，默认）、草稿上限 3、关闭查找
ours main_d12   engine/build/q4d_spec X=1
ours main_d3    engine/build/q4d_spec Q4D_LOOKUP_D=3
ours main_nolk  engine/build/q4d_spec Q4D_LOOKUP=0
# 同内容不同长度（主线与关闭查找）
log "ctl start"
( echo "== main_d12"; bash bench/ctl_len.sh /tmp/ctlp /tmp/ov_ctl_d12
  echo "== main_nolk"; Q4D_LOOKUP=0 bash bench/ctl_len.sh /tmp/ctlp /tmp/ov_ctl_nolk ) > $O/ctl.log 2>&1
log "ctl done"

# 2) 检查点 12-07（独立 worktree 编译）
log "ckpt build"
( cd $R && git worktree add -q ~/work/ckpt m4-checkpoint-2026-12-07 2>/dev/null; cd ~/work/ckpt && export PATH=/usr/local/cuda/bin:$PATH && \
  cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build engine/build -j 10 --target q4d_spec > $O/ckpt_build.log 2>&1 )
if [ -x ~/work/ckpt/engine/build/q4d_spec ]; then
  ours ckpt_1207 ~/work/ckpt/engine/build/q4d_spec X=1
else log "ckpt build failed"; fi

# 3) llama.cpp 基线：不投机 / MTP 1-3 步；标准 3 条 + 24 条 + 长上下文 + 智能体
log "llama.cpp start"
LF=$(ls /tmp/longp/*.txt /tmp/xlp/*.txt /tmp/agentp/*.txt | paste -sd,)
( CTX=131072 ADAPT24=1 LONGFILES="$LF" ARMS="raw mtp1 mtp2 mtp3" flock ~/gpu.lock bash bench/llamacpp_server_bench.sh UD-Q4_K_XL ) > $O/llamacpp.log 2>&1
log "llama.cpp done"

# 收尾
mkdir -p bench/results/2026-12-09-overnight && cp -r $O/* bench/results/2026-12-09-overnight/ && bash scripts/backup_results.sh >> $O/progress.log 2>&1
log "ALL DONE"
echo DONE >> $O/progress.log
