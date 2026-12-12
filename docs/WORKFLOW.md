# 工作流

## 机器
- 云服务器：RTX 5090 32GB，14 核，120GB 内存，Ubuntu 24.04，按量计费的云实例。
- 系统盘 450GB（随实例生命周期，放模型、工具链、编译产物）；数据盘 50GB（只放必须保留的：代码、结果、剖析记录、笔记）。
- **内存上限 64GB**：机器有 120GB，远超有代表性的消费级配置。初始化时执行 `sudo systemctl set-property user-$(id -u).slice MemoryMax=64G MemorySwapMax=0`（cgroup v2，持久生效）。这样 ubuntu 用户的所有进程，包括 mmap 的 GGUF 页缓存和 pinned 主机内存，合计不超过 64GB。然后用 `systemctl show user-$(id -u).slice -p MemoryMax` 和一个超量分配测试验证。所有基准都必须在这个限制下跑。
- 登录：`ssh q5090`（`q5090` 是本机 `~/.ssh/config` 里给服务器起的别名，脚本里都用这个名字）。密码和密钥不入库。

## 代码与同步
- 本机（开发用的 Windows 电脑）上的工作副本是源仓库（git）。
- 服务器数据盘上放一个裸仓库 `$DATA/qwen4/repo.git`，本机 `git push server` 即同步到数据盘。
- 服务器工作区 `~/work/qwen4`（系统盘）从裸仓库拉取、编译、运行。
- 结果与剖析文件：`scripts/backup_results.sh` 把 `~/work/qwen4/bench/results` 和 `~/work/profiles` 同步到 `$DATA/qwen4/`。
- `$DATA` 为数据盘挂载点，初始化服务器时确认后写入 `scripts/remote.env`。

## 难点任务的双实现
对数值 / 性能关键、实现难度高的任务：
1. 写任务说明 `docs/m4/<名字>-TASK.md`（背景、实测数字、目标、逐位约束、回退开关、验证命令）。
2. Claude 自己实现一版（分支 `exp/<名字>-claude`）；同一份说明交给本机 Codex：`scripts/codex_attempt.sh <task.md> <名字> astra high`，即 **gpt-6.3-astra、思考强度 high**（12-12 起；不再用 6.2 / sol），结果在 `../Qwen-attempts/<名字>-astra`（分支 `attempt/<名字>-astra`），总结写到 `docs/attempts/`。Codex 沙箱不能提交时由 Claude 代为提交。
3. Claude 额度紧时也可以把 `docs/m4/*-PROMPT-DUET.md` 交给读 GitHub 仓库的 Claude Duet，它开 PR（不合并）。
4. 都在 5090 上用 `scripts/server/attempt_test.sh` 逐位对拍 + 逐 T 计时（`E2E=1` 加智能体与原 24 条），`scripts/server/vbench_h2h.sh` 同一时段两两对比；取较好者或按 T 组合优点合入 main。

## 网络（2026-12-04 实测）
- 服务器出口限速 100Mbps（按流量计费）。hf-mirror 单连接会中途卡死；用 aria2 16 连接从 ModelScope（`modelscope.cn/models/<repo>/resolve/master/<file>`）下载可跑满约 11 MB/s，下完用 HF 的 sha256 校验（`~/models/*/SHA256SUMS`）。
- GitHub：服务器上 `git fetch` 连 github.com 会显示成功但拿不到新提交（12-12 发现）。拉第三方仓库（如 Strata）时在本机 fetch，打增量 `git bundle` 传到服务器再 fetch。本仓库推送：本机 `git push server`（裸仓库）+ `git push github main`（GitHub 仓库 skm12323/Qwen，SSH）。
- pip 用阿里云镜像（`~/.config/pip/pip.conf`）。
- 注意：远程 `pkill -f`/`pgrep -f` 的模式若出现在自身命令行里会杀掉 ssh 会话本身，用 `pidof` 或 `[x]` 括号技巧。

## GPU 使用约定（多个 agent 共用一张 5090）
- 统一写法：`flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G <命令>`；服务器上的长任务写成脚本文件，用 `setsid nohup` 启动，本机另开等待脚本，完成或失败时回报。
- 任何占用 GPU 的任务（基准、剖析、模型推理、训练/仿真）都用 `flock ~/gpu.lock <命令>` 包起来，串行执行。
- 编译、纯 CPU 脚本、读文件不需要加锁。
- 测速必须在持锁期间完成，结果才可信。

## 备份与 checkpoint
- 服务器数据盘：`scripts/backup_results.sh`（结果、剖析、日志 → `/data/qwen4`）。
- checkpoint：git 标签（`m4-checkpoint-2026-12-07`、`m5-checkpoint-2026-12-12`），加上本机 `server-backup/<日期>/`（gitignore）。备份内容包括：
  - 全部分支的 git bundle；
  - llama.cpp 补丁及其基线；
  - 草稿模型的训练张量与 sha256；
  - 服务器测试脚本、`/tmp` 下的基准提示集；
  - draft-train 的小文件、结果与日志。
  每个 checkpoint 都附 `README.txt` 写明重建步骤。公开模型、编译产物、101 GB 特征不备份。
