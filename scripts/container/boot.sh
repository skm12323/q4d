#!/usr/bin/env bash
# 容器开机后执行一次（没有 systemd，服务不会自动起来）：
#   1. 在 2222 端口起只认公钥的 sshd（平台开放端口映射到外网）；
#   2. 尝试启用 cgroup v2 的 memory 子组（memrun 的首选模式），不可写时 memrun 自动用 watch 模式；
#   3. 起全局内存看门狗 memwatch（默认 64G）；
#   4. 把 systemd-run 替身加进 root 的 PATH，现有基准脚本不用改。
# 用法（WebSSH 里）：bash /root/shared-nvme/work/qwen4/scripts/container/boot.sh [看门狗上限，默认 64G]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LIMIT=${1:-64G}
chmod +x "$HERE/memrun" "$HERE/memwatch" "$HERE/shims/systemd-run" 2>/dev/null

# 1. sshd :2222（conda 环境自带的 sshd；系统路径里没有）
SSHD=$(command -v sshd || echo /base/mambaforge/bin/sshd)
if ! pgrep -f "sshd -p 2222" >/dev/null; then
    mkdir -p /run/sshd
    "$SSHD" -p 2222 -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password \
        && echo "sshd :2222 已启动" || echo "sshd :2222 启动失败"
else
    echo "sshd :2222 已在运行"
fi

# 2. cgroup
"$HERE/memrun" --check | head -1
if [ "$("$HERE/memrun" --check | head -1)" != "mode: cgroup2" ]; then "$HERE/memrun" --setup || true; fi
echo "memrun $("$HERE/memrun" --check | head -1)"

# 3. 看门狗
if ! pgrep -f "container/memwatch" >/dev/null; then
    nohup "$HERE/memwatch" "$LIMIT" >/dev/null 2>&1 &
    echo "memwatch 已启动（上限 $LIMIT，日志 ${MEMWATCH_LOG:-/root/shared-nvme/logs/memwatch.log}）"
else
    echo "memwatch 已在运行"
fi

# 4. PATH：替身目录放最前。写在 .bashrc 第一行：Ubuntu 的 .bashrc 对非交互 shell 会在开头提前返回，
#    放在最前面才能让 `ssh 主机 命令` 这种非交互调用也拿到替身。
LINE="export PATH=\"$HERE/shims:$HERE:\$PATH\""
grep -qF "$HERE/shims" /root/.bashrc 2>/dev/null || { printf '%s\n%s\n' "$LINE" "$(cat /root/.bashrc 2>/dev/null)" > /root/.bashrc.new && mv /root/.bashrc.new /root/.bashrc; echo "已把 systemd-run 替身加进 PATH（/root/.bashrc 第一行）"; }
