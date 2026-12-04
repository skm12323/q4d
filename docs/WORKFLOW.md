# 工作流

## 机器
- 云服务器：RTX 5090 32GB，14 核，120GB 内存，Ubuntu 24.04，中卫四区，按量计费。
- 系统盘 450GB（随实例生命周期，放模型、工具链、编译产物）；数据盘 50GB（只放必须保留的：代码、结果、剖析记录、笔记）。
- **内存上限 64GB**：机器有 120GB，远超有代表性的消费级配置。初始化时执行 `sudo systemctl set-property user-$(id -u).slice MemoryMax=64G MemorySwapMax=0`（cgroup v2，持久生效）。这样 ubuntu 用户的所有进程，包括 mmap 的 GGUF 页缓存和 pinned 主机内存，合计不超过 64GB。然后用 `systemctl show user-$(id -u).slice -p MemoryMax` 和一个超量分配测试验证。所有基准都必须在这个限制下跑。
- 登录：`ssh q5090`（本机 `~/.ssh/config`，密钥 `~/.ssh/qwen4_5090`）。密码不入库。

## 代码与同步
- 本机 `C:\Users\lenovo\Qwen` 是源仓库（git）。
- 服务器数据盘上放一个裸仓库 `$DATA/qwen4/repo.git`，本机 `git push server` 即同步到数据盘。
- 服务器工作区 `~/work/qwen4`（系统盘）从裸仓库拉取、编译、运行。
- 结果与剖析文件：`scripts/backup_results.sh` 把 `~/work/qwen4/bench/results` 和 `~/work/profiles` 同步到 `$DATA/qwen4/`。
- `$DATA` 为数据盘挂载点，初始化服务器时确认后写入 `scripts/remote.env`。

## 难点任务的双实现
对数值/性能关键、实现难度高的任务（如 GDN 分块 kernel、QSA 稀疏注意力、megakernel、MTP 状态回滚）：
1. Claude 自己实现一版。
2. 同一份任务说明交给本机 Codex（`scripts/codex_attempt.sh`），默认 `gpt-6.2-sol`、思考强度 `high`；只有特别难且 sol 结果不理想时才用 `gpt-6.2-astra`（额度消耗快），强度 `high`，不用 max/ultra。
3. 两版都在 5090 上跑正确性对齐与性能测试，取较好者（或合并优点），记录到 `docs/attempts/`。

## 网络（2026-12-04 实测）
- 服务器出口限速 100Mbps（按流量计费）。hf-mirror 单连接会中途卡死；用 aria2 16 连接从 ModelScope（`modelscope.cn/models/<repo>/resolve/master/<file>`）下载可跑满约 11 MB/s，下完用 HF 的 sha256 校验（`~/models/*/SHA256SUMS`）。
- GitHub 直连极慢：本机运行 `scripts/tunnel.sh`（自动重连的反向隧道），服务器 git 对 github.com 走 `127.0.0.1:17897` → 本机 Clash 7897。
- pip 用阿里云镜像（`~/.config/pip/pip.conf`）。
- 注意：远程 `pkill -f`/`pgrep -f` 的模式若出现在自身命令行里会杀掉 ssh 会话本身，用 `pidof` 或 `[x]` 括号技巧。

## GPU 使用约定（多个 agent 共用一张 5090）
- 任何占用 GPU 的任务（基准、剖析、模型推理、训练/仿真）都用 `flock ~/gpu.lock <命令>` 包起来，串行执行。
- 编译、纯 CPU 脚本、读文件不需要加锁。
- 测速必须在持锁期间完成，结果才可信。
