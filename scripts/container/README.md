# 容器环境（无 systemd）下的内存限制

适用于并行科技等云容器。这类容器没有 systemd，现有脚本里的 `systemd-run --user --scope -p MemoryMax=…` 用不了。

| 文件 | 作用 |
|---|---|
| `memrun <上限> <命令…>` | 单任务内存上限。优先用 cgroup v2 子组的 `memory.max`，其次 cgroup v1；cgroup 不可写时用 watch 模式：每 0.5 s 统计进程树的匿名 + 共享 + 锁页内存，超限即结束任务。`memrun --check` 查看会用哪种模式，`memrun --setup` 启用 cgroup v2 子组。 |
| `memwatch [上限] [间隔]` | 全局看门狗。整个容器的用量（`memory.current − inactive_file`）超过上限（默认 64G）时，结束占用最大的非保护进程。sshd、shell 等受保护；日志写到 `/root/shared-nvme/logs/memwatch.log`。 |
| `shims/systemd-run` | `systemd-run` 的替身，把 `-p MemoryMax=X 命令` 转成 `memrun X 命令`。目录放在 PATH 最前面后，现有基准脚本不用改。 |
| `boot.sh [上限]` | 开机后执行一次：起 2222 端口只认公钥的 sshd，尝试启用 cgroup v2 子组，起 memwatch，把替身加进 PATH。 |

## 规矩（与原服务器一致）
- 整个容器 ≤ 64G，由 memwatch 守住；平台的硬上限是 120G，不会先触发。
- 重进程（引擎、训练、框架基准）各自 ≤ 56G：脚本里原有的 `systemd-run … -p MemoryMax=56G` 经替身变成 `memrun 56G`。
- GPU 互斥仍用 `flock ~/gpu.lock`。

## 注意
- 不能用 `ulimit -v` / `prlimit --as`：CUDA 初始化时会预留很大的虚拟地址空间，一限就起不来。
- watch 模式不计映射的文件页（mmap 的 GGUF）。这部分可回收，cgroup 也不当硬占用；锁页内存（如 11.5 GB 的 PLE 表）会计入。
- 容器重启后要重新执行 `boot.sh`。
