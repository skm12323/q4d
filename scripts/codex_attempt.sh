#!/usr/bin/env bash
# 把一份任务说明交给本机 Codex 独立实现，结果写在单独的 git worktree 里，便于和 Claude 的版本对比。
# 用法: scripts/codex_attempt.sh <task.md> <name> [sol|astra] [effort]
# 默认 astra + high（2026-12-12 起 astra = gpt-6.3-astra；12-08 起不再用 sol）。
set -euo pipefail
task="$1"; name="$2"; tier="${3:-astra}"; effort="${4:-high}"
case "$tier" in
  sol)   model="gpt-6.2-sol" ;;
  astra) model="gpt-6.3-astra" ;;
  *) echo "tier must be sol or astra" >&2; exit 1 ;;
esac
root="$(git rev-parse --show-toplevel)"
wt="$root/../Qwen-attempts/$name-$tier"
mkdir -p "$root/docs/attempts"
git -C "$root" worktree add -q -b "attempt/$name-$tier" "$wt" HEAD
codex exec -m "$model" -c model_reasoning_effort="$effort" -s workspace-write -C "$wt" \
  -o "$root/docs/attempts/$name-$tier.md" < "$task"
echo "Codex 版本在: $wt  (分支 attempt/$name-$tier)；总结: docs/attempts/$name-$tier.md"
