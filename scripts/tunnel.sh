#!/usr/bin/env bash
# 本机运行：保持一条反向隧道，让服务器的 GitHub 流量走本机 Clash（127.0.0.1:7897 → 服务器 127.0.0.1:17897）。
# 断线后 5 秒自动重连。服务器端已设 git config http.https://github.com.proxy http://127.0.0.1:17897
while true; do
  ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -N -R 17897:127.0.0.1:7897 q5090
  echo "$(date '+%F %T') tunnel exited ($?), reconnecting in 5s" >&2
  sleep 5
done
