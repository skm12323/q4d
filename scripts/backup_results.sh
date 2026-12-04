#!/usr/bin/env bash
# 在服务器上运行：把工作区里不可再生的产物（基准结果、剖析记录、笔记）同步到数据盘。
# 模型、编译产物不备份（可重新下载/生成）。
set -euo pipefail
DATA="${DATA:-/data/qwen4}"
WORK="${WORK:-$HOME/work/qwen4}"
mkdir -p "$DATA/results" "$DATA/profiles" "$DATA/logs"
[ -d "$WORK/bench/results" ] && rsync -a "$WORK/bench/results/" "$DATA/results/"
[ -d "$HOME/work/profiles" ] && rsync -a --include='*/' --include='*.nsys-rep' --include='*.ncu-rep' --include='*.sqlite' --include='*.txt' --include='*.csv' --exclude='*' "$HOME/work/profiles/" "$DATA/profiles/"
[ -d "$HOME/logs" ] && rsync -a "$HOME/logs/" "$DATA/logs/"
# 工作区里未推送的提交也推到数据盘裸仓库
if [ -d "$WORK/.git" ]; then git -C "$WORK" push -q origin --all 2>/dev/null || true; fi
echo "backup done -> $DATA ($(du -sh "$DATA" | cut -f1))"
