#!/usr/bin/env bash
# 新机器 / 新容器的环境检查：本项目引擎、训练和对比基准依赖的各项是否满足。只读，不安装也不修改任何东西。
# 用法：bash env_check.sh
echo "== 系统";       uname -a; cat /etc/os-release 2>/dev/null | grep PRETTY; echo "CPU 核数: $(nproc)"
echo "== 内存";       free -g | head -2; echo "cgroup 内存上限: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)"
echo "锁页内存上限 ulimit -l: $(ulimit -l)"
echo "== 磁盘";       df -h / /root /root/shared-nvme 2>/dev/null | sort -u
echo "== GPU";        nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,power.limit,pcie.link.gen.max,pcie.link.width.max --format=csv 2>&1
nvidia-smi 2>&1 | grep -E "CUDA Version|MIG|vGPU" | head -3
nvidia-smi -q 2>/dev/null | grep -iE "Virtualization Mode|Host VGPU|vGPU Software|Compute Mode" | head -5
echo "== CUDA 工具链"; ls -d /usr/local/cuda* 2>/dev/null; command -v nvcc && nvcc --version | tail -2
echo "== Python / PyTorch"; python3 -c "import torch,sys;print(sys.version.split()[0],'torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '');print('cap',torch.cuda.get_device_capability(0) if torch.cuda.is_available() else '')" 2>&1
echo "== 构建工具";   for t in gcc g++ cmake ninja git make; do printf "%-6s " $t; command -v $t >/dev/null && $t --version 2>&1 | head -1 || echo "缺"; done
echo "== 进程管理";   printf "systemd: "; [ -d /run/systemd/system ] && echo 有 || echo 无; printf "flock: "; command -v flock >/dev/null && echo 有 || echo 缺; printf "sudo: "; command -v sudo >/dev/null && echo 有 || echo "无（当前用户 $(id -un)）"
echo "== 剖析工具权限"
cat /proc/driver/nvidia/params 2>/dev/null | grep -i RmProfilingAdminOnly || echo "（无法读取 RmProfilingAdminOnly）"
command -v nsys ncu 2>/dev/null
echo "== 网络"
for u in https://huggingface.co https://github.com https://pypi.org https://hf-mirror.com; do printf "%-26s " $u; curl -s -o /dev/null -m 8 -w "%{http_code} %{time_total}s\n" $u || echo 失败; done
echo "== 下载带宽（hf-mirror 上 100 MB 片段）"
curl -s -m 30 -r 0-104857599 -o /dev/null -w "%{speed_download} B/s\n" -L https://hf-mirror.com/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf 2>&1 || echo 失败
