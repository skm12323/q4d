#!/usr/bin/env bash
# 绕开 Clash TUN 直连服务器：自动找出非 TUN（网关不是 198.18.x）的默认路由对应的本机地址，ssh -b 绑定它。
# 本机网络会在校园网 / 手机热点之间切换，所以每次调用时重新检测。找不到时退回普通 ssh（走代理）。
# 用法：scripts/qssh.sh [ssh 参数] q5090 '命令'；git 用 GIT_SSH_COMMAND="bash scripts/qssh.sh"
ip=$(route print -4 2>/dev/null | awk '$1=="0.0.0.0" && $2=="0.0.0.0" && $3 !~ /^198\.18\./ {print $4; exit}')
if [ -n "$ip" ]; then exec ssh -b "$ip" -o ConnectTimeout=20 -o ServerAliveInterval=30 "$@"; else exec ssh "$@"; fi
