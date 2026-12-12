# q4d：Qwen4-35B-A3B 单路解码引擎

针对 Qwen4-35B-A3B（UD-Q4_K_XL GGUF）在单张 RTX 5090（sm_120，32 GB）上的单路解码做极限优化。llama.cpp 负责加载与预填充，并作为数值参考；解码路径（投机起草、验证、提交）全部由自研 CUDA 引擎在 GPU 上完成。

**硬约束：贪心输出与 llama.cpp 逐步解码逐位一致。** 每次改动都要通过 `Q4D_VERIFY_CHECK=1`（T = 1..13 的 logits、隐藏状态、所有前缀提交逐位对拍），端到端要求 GPU == GREEDY 与 SPEC == GREEDY。

## 现状（2026-12-12，标签 `m5-checkpoint-2026-12-12`）

单路解码 tok/s，贪心、关思考，不含预填充（详见 [bench/BASELINES.md](bench/BASELINES.md)）：

| 负载 | 本引擎 | Strata 7db50583b 最佳档 | llama-server（12-04） |
|---|---|---|---|
| 原 24 条：代码 / 英文 / 中文 | **671 / 427 / 435** | 671 / 432 / 320 | 197 / 151 / —（标准 3 条提示，MTP 深度 2） |
| 编码智能体（n=1024）：改代码 / 复述 / 多轮 | **1341 / 1033 / 1176** | 916 / 859 / 868 | — |
| 不投机单步（T=1） | ~295（3.39 ms/步） | ~303 | 173 |

- 长上下文：96K 预填充 17 s、解码 413；269K 370；468K 391；936K 预填充 5.3 分钟、解码 343（主机 KV + GPU 热区缓存，全部逐位一致）。
- Strata 的输出与 llama.cpp 不逐位一致（BF16 张量、张量核 int8 验证）；本引擎逐位一致。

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

## 构建与运行（服务器）

```bash
# llama.cpp：基线 4f96610ea（2026-12-06 主线）上依次 git am engine/patches/*.patch，然后正常编译到 ~/src/llama.cpp/build
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR=$HOME/src/llama.cpp -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc
cmake --build engine/build --target q4d_spec -j 10

M=~/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
# q4d_spec <shard1> <生成 token 数> <MTP 最大深度> "<提示>" | @<提示文件>
Q4D_SUBVOCAB=engine/data/sub64k_p1.i32 engine/build/q4d_spec $M 256 5 "Write a Python function ..."
Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/agentp/agent_edit_0.txt   # 逐位对拍
Q4D_VERIFY_BENCH=30 engine/build/q4d_spec $M 64 5 "..."                        # T=1..13 固定窗口验证耗时
```

- 长上下文推荐：`LLAMA_KV_HOST=1`（1M 用 `=2`）`QWEN4_QSA_QCHUNK=256 Q4D_UBATCH=4096`；预填充不要开 `GGML_CUDA_HOST_ZERO_COPY`。
- 所有 GPU 任务都用 `flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G ...` 包起来（见 [docs/WORKFLOW.md](docs/WORKFLOW.md)）。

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
