# q4d：Qwen4-35B-A3B 单路解码引擎

针对 Qwen4-35B-A3B（UD-Q4_K_XL GGUF）在单张 RTX 5090（sm_120，32 GB）上的单路解码做极限优化。llama.cpp 负责加载与预填充，并作为数值参考；解码路径（投机起草、验证、提交）全部由自研 CUDA 引擎在 GPU 上完成。

**硬约束：投机解码的输出与本引擎自身的单步（T = 1）贪心解码逐位一致。** 每次改动都要通过 `Q4D_VERIFY_CHECK=1`（T = 1..13 的验证前向与单步前向的 logits、隐藏状态、所有前缀提交逐位对拍），端到端要求 GPU == GREEDY 与 SPEC == GREEDY（两者都和引擎单步贪心比）。

本引擎的单步解码与 llama.cpp 的单步解码数值接近，但**不保证逐位一致**：两边的 kernel 实现不同（例如累加次序），长生成里会在几十个 token 后出现分叉（实测 KL 0.003–0.044、top-1 一致率 90–99%，见 [docs/M4-LONGCTX.md](docs/M4-LONGCTX.md)）。`Q4D_LLAMA_REF=1` 可以额外打印与 llama.cpp 贪心的 token 对比。

## 现状（2026-12-12，标签 `m5-checkpoint-2026-12-12`）

单路解码 tok/s，贪心、关思考，不含预填充（详见 [bench/BASELINES.md](bench/BASELINES.md)）：

| 负载 | 本引擎 | Strata 7db50583b（每列取最佳档） | llama-server（12-04） |
|---|---|---|---|
| 原 24 条：代码 / 英文 / 中文 | 671 / 427 / **435** | 671 / 432 / 349 | 197 / 151 / —（标准 3 条提示，MTP 深度 2） |
| 编码智能体（n=1024）：改代码 / 复述 / 多轮 | **1341 / 1033 / 1176** | 916 / 859 / 868 | — |
| 不投机单步（T=1） | ~295（3.39 ms/步） | ~303 | 173 |

- 通用对话（Spec-Bench 子集 130 条）：开思考时本引擎在 MT-Bench / 问答 / RAG 领先 Strata 8–14%；关思考时 Strata 在对话 / 问答 / RAG / 翻译领先 5–10%（见 `bench/BASELINES.md` 12-13 一节）。上表的智能体与代码负载是本引擎最强的场景。
- 长上下文：96K 预填充 17 s、解码 413；269K 370；468K 391；936K 预填充 5.3 分钟、解码 343（主机 KV + GPU 热区缓存，投机输出与引擎单步贪心全部逐位一致）。
- 两边的输出都不和 llama.cpp 逐位一致：Strata 用 BF16 张量和张量核 int8 验证；本引擎与自身单步贪心逐位一致，与 llama.cpp 只是数值接近（见上）。

**这些数字怎么读：**
- 表中 q4d 使用社区微调的 [N2a 草稿层](docs/release/mtp-n2a/README.md) 和草稿子词表 `engine/data/sub64k_p1.i32`。与 Qwen 12 月 7 日更新的 MTP 层相比，N2a 英文快约 2%、中文快约 4%、短代码慢约 5%，智能体三类差异均小于 1%。详见[草稿层对比](bench/BASELINES.md)。
- 计时口径不同：Strata 取服务端 timings，本引擎取 GPU 循环内计时，都不含预填充。每条提示只跑一遍（12-12 一天内 N2a 与上一版对比跑过三遍，结果一致）。
- 两边生成的文本不同，所以每类的总 token 数也不同（例如原 24 条代码类：本引擎 1727 token、Strata 1616 token），tok/s 是“各自总 token / 各自总时间”。
- Strata 一列是每列各自的最佳档（代码、英文来自 `draftvocab` / `dv_arch`，中文来自 `base`），不是同一个配置；各档完整数字见 [bench/BASELINES.md](bench/BASELINES.md)。
- 智能体提示由 `bench/make_agent_prompts.py` 在运行时从 llama.cpp 和本仓库源文件切出来，没有提交到仓库；换了源码版本，提示内容就会变。

## 架构概览

- **预填充**：llama.cpp（打了本仓库 `engine/patches/` 的 3 个补丁：主机 KV、QSA 查询分块预填充、预填充后收缩 ubatch）。引擎 attach 到 llama 的 KV / GDN 状态后接管解码。
- **投机循环**（`engine/src/q4d/spec_loop.*`，GPU 常驻，CUDA graph + PDL）：MTP 草稿（`mtp.*`，默认 `~/models/mtp-n2a`，最多 5 步、自适应深度）与后缀查找草稿（最长匹配 96，窗口最长 13 行）二选一；一次验证前向 T ≤ 13 行；接受后按前缀提交。
- **验证前向**（`decode_verify.cpp`）：T ≤ 4 走浅路径；T = 5..13 走深验证专用 kernel：
  - 专家：`k_expert_gemv_deep_groups2`；
  - 稠密投影：`k_gemv2_dense_deep`；
  - 深路由：`k_gate_router4_deep`；
  - HC：`gemv_hc_split_deep2` / `k_hc_up_mix_deep2`，T = 5..6 用多值归约版；
  - GDN：深窗快照 + 提交重放；
  - QSA：索引器 cluster 选块与分块打分。
  所有多行版本都保持每个输出的累加次序与单步相同（例如 `warp_sum_multirow` 转置蝶形归约）。
- **长上下文**：KV 放 pinned 主机内存（`LLAMA_KV_HOST`），引擎经 UVA 读并在 GPU 维护每层 8192 池的热区缓存（`kv_cache.cu`）；索引器容量 1M（`IDX_MAX_POOLS = 262144`）、大池数快速选块；MTP K/V 在 600K 以内放显存。

## 测试机规格（全部数字均在这台机器上测得）

| 项 | 规格 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090，32 GB GDDR7（32607 MiB），功耗上限 575 W，SM 最高 3090 MHz，显存 14001 MHz |
| 驱动 / CUDA | 595.58.03 / CUDA 13.0（nvcc 13.0） |
| PCIe | Gen5 ×16（主机 → 显卡实测 memcpy 56.5 GB/s，GPU 直读 pinned 内存 51.4 GB/s） |
| CPU | Intel Xeon Gold 6530，14 vCPU（每核 1 线程，云实例） |
| 内存 | 120 GB；所有测试进程用 `systemd-run --scope -p MemoryMax=56G` 限制在 56 GB 以内（模拟消费级配置） |
| 系统 | Ubuntu 24.04.3 LTS，内核 6.8.0-78 |

## 运行要求

- GPU：RTX 5090（sm_120，32 GB）。kernel 只为 `sm_120a` 编译，其他卡不能运行。
- 主机内存：约 64 GB。PLE 表（约 11.5 GB）常驻 pinned 主机内存；长上下文时 KV 也放在主机内存（1M 上下文需要更多）。
- CUDA 13.0（开发机用 `/usr/local/cuda-13.0`），CMake + Ninja，Linux。
- 模型：Unsloth 发布的 `Qwen4-35B-A3B` `UD-Q4_K_XL` GGUF（两个分片）。引擎按这个量化方案写死了张量类型（例如 `token_embd` 和 PLE 表必须是 IQ4_NL），加载时会检查张量类型和主要形状（专家、词表、嵌入），不符合就报错退出；其他量化（包括同一模型的其他 GGUF）不受支持。

### 使用 N2a 复现基准

1. 下载 [`qwen4-35b-a3b-mtp-n2a.gguf`](https://github.com/skm12323/q4d/releases/download/mtp-n2a-v1/qwen4-35b-a3b-mtp-n2a.gguf)（约 594 MB，见 [mtp-n2a-v1 发布说明](https://github.com/skm12323/q4d/releases/tag/mtp-n2a-v1)）。它只包含 `blk.40.*` 的 30 个 MTP 张量，不能单独推理。
2. 准备 [Unsloth 的两个 UD-Q4_K_XL 分片（修订 85a5118）](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL)。上游 `main` 的同名分片 1 已更新，复现实测结果请按哈希选择文件。
3. 按 [N2a 安装与校验步骤](docs/release/mtp-n2a/README.md#installation) 核对三个文件，用 [mtp_sidecar.py](tools/mtp_sidecar.py) 将补丁写入分片 1 的**副本**，并链接分片 2。下方运行示例中的 `M` 指向打好补丁的分片 1。

### 其他草稿层

也可以直接使用原分片自带的 MTP 层，或按以下步骤从 Qwen 12 月 7 日的 MTP 权重重建对照组。

  1. 从 ModelScope `unsloth/Qwen4-35B-A3B-GGUF` 下载 `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`（2,006,805,984 B，对应 HF 修订 e45bb952）；
  2. `python docs/draft-train/tools/mtp_weights.py mtp-Qwen4-35B-A3B-Q8_0.gguf mtp_init.pt`；
  3. 复制一份 UD-Q4_K_XL 分片 1（例如 `~/models/mtp-new/…-00001-of-00002.gguf`，分片 2 软链或复制到同一目录），然后
     `python docs/draft-train/tools/mtp_requant.py mtp_init.pt <原版分片 1> --deq-out mtp_deq.pt --patch <分片 1 副本>`。
     它把 MTP 层（`blk.40`）按原张量类型重新量化后原位写入，其余张量不变；开发机上得到的分片 1 sha256 以 `a61c6275f378a246` 开头。
  4. 运行基准脚本前，用 `export M=...` 指向所选模型的分片 1。

这两个脚本需要 PyTorch 与 llama.cpp 的 `gguf-py`；`mtp_requant.py` 调用 libggml 做量化（`GGML_BASE_LIB` 指向 `libggml-base.so`）。

## 构建与运行（服务器）

```bash
# llama.cpp：基线 4f96610ea（2026-12-06 主线）上依次 git am engine/patches/*.patch，然后正常编译到 ~/src/llama.cpp/build
#   （需要 -DGGML_CUDA=ON，引擎会链接 build/bin 下的 libllama / libggml*）
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR=$HOME/src/llama.cpp -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc
cmake --build engine/build --target q4d_spec -j 10

export M=~/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
# q4d_spec <shard1> <生成 token 数> <MTP 最大深度> "<提示>" | @<提示文件>
# q4d_spec 是研究与基准用的命令行工具，不是服务端：一次只跑一条提示，提示模板固定为
# 单轮 user + 关思考（<think></think>），不支持多轮对话、采样或流式输出。
Q4D_SUBVOCAB=engine/data/sub64k_p1.i32 engine/build/q4d_spec $M 256 5 "Write a Python function ..."
Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/agentp/agent_edit_0.txt   # 逐位对拍
Q4D_VERIFY_BENCH=30 engine/build/q4d_spec $M 64 5 "..."                        # T=1..13 固定窗口验证耗时
```

- 长上下文推荐：`LLAMA_KV_HOST=1`（1M 用 `=2`）`QWEN4_QSA_QCHUNK=256 Q4D_UBATCH=4096`；预填充不要开 `GGML_CUDA_HOST_ZERO_COPY`。
- 所有 GPU 任务都用 `flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G ...` 包起来（见 [docs/WORKFLOW.md](docs/WORKFLOW.md)）。

### 服务端（开发中）

`q4d_server` 把引擎包成 OpenAI 兼容的本地服务（流式、排队、仅贪心），见 [engine/server/README.md](engine/server/README.md)。HTTP 层已测试，GPU 部分尚未在 5090 上验证。

### 基准脚本（`bench/`）
| 脚本 | 内容 |
|---|---|
| `adapt24.sh` | 原 24 条（代码 / 英文 / 中文各 8 条），每类总 token / 总时间 |
| `agent24.sh` | 编码智能体三类各 8 条（`make_agent_prompts.py` 生成），n = 1024 |
| `ctl_len.sh`、`long_ctx.sh` | 同内容不同长度、长上下文（含与 llama.cpp 贪心对拍） |
| `nsys_vbench.sh` + `vbench_split.py` | 固定窗口验证的 nsys 剖析，按 T 拆分各类 kernel |
| `strata_main_bench.sh` | Strata 主线对比（base / draftvocab / `dv_arch` / `dv_archx` 档） |
| `scripts/server/attempt_test.sh` | 在独立 worktree 编译某分支，逐位对拍 + 逐 T 计时；`E2E=1` 再跑上面两套端到端 |

### 常用开关（新路径默认开，置 0 回退）
`Q4D_EXPERT_DEEP2`、`Q4D_DENSE_DEEP`、`Q4D_ROUTER_DEEP4`、`Q4D_HC_DEEP2`、`Q4D_GDN_DEEP_OLD=1`、`Q4D_IDXSEL_FAST`、`Q4D_MTP_MERGE`、`Q4D_LOOKUP_P=min,thr,kmax,alpha`（默认 8,0.6,96,0.3）、`Q4D_ADAPT=td,tv`（默认 0.65,0.5）、`Q4D_TREE_SIM=1`（仅统计）。

## 文档

- [docs/TODO.md](docs/TODO.md)：当前待办、全部优化记录与实测数字（最新、最全）。
- [docs/README.md](docs/README.md)：文档索引（任务说明、双实现记录、草稿模型训练、历史阶段文档）。
- [docs/WORKFLOW.md](docs/WORKFLOW.md)：机器、同步、GPU 约定、双实现流程、备份。

## 目录
- `engine/`：自研引擎（`src/q4d` 引擎、`tools` 可执行程序、`microbench` 微基准、`patches` llama.cpp 补丁、`data` 草稿子词表）
- `bench/`：基准脚本、提示、结果（`bench/results/<日期>-*`）
- `docs/`：待办、任务说明、记录
- `scripts/`：远程执行（`qssh.sh`）、双实现（`codex_attempt.sh`）、备份、服务器测试工具（`scripts/server/`）
- `tools/`：分析与回放脚本

## 许可证

本项目的代码与文档采用 [MIT License](LICENSE)。GitHub Releases 中单独分发的 N2a 权重采用 [Apache License 2.0](docs/release/mtp-n2a/LICENSE)，修改说明见[模型卡](docs/release/mtp-n2a/README.md)。Git 源码树不包含模型权重。其他第三方材料的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
