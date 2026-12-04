# 任务说明：Qwen4-35B-A3B 单路 decode 自研引擎方案

你要独立写一份**技术方案**（不是代码），用于决定接下来几个月怎么实现一个只服务 Qwen4-35B-A3B、只针对 RTX 5090 的单路解码引擎。另有一位工程师会独立写另一份方案，最后会被比较，所以请给出具体、可检验的判断，不要泛泛而谈。

## 背景（已核实）

**模型**（`qwen4exp` 架构，与 Qwen3.8-Flash-Next 同构）：40 层 = 10 ×（3 层 Gated DeltaNet + 1 层 Qwen Sparse Attention），每层后接 MoE；hidden 2048；vocab 248,320；256 路由专家 top-8 + 1 共享专家，专家 intermediate 512；QSA：索引器（4 query 头、1 key 头）以 4 token 为块打分，每个 query 取 top-512 块（2,048 token），16 query / 2 KV 头，head_dim 256，模型按 NVFP4 KV 训练；4 路残差流（hyper-connection），每个子层前后有秩 256 的门控混合；第 2 层有 20.5B 参数的 n-gram 查表（Engram/PLE，每 token 读约 16 行，放主机内存）；一个 MTP 层（官方 GGUF 的 blk.40，深度 1/2/3 接受率约 0.89/0.68/0.5）；原生 1M 上下文。第三方 DFlash2 草稿模型 `RadixArk/Qwen4-35B-A3B-Dflash2` 也存在（395M，5 层 GQA）。

**硬件**：单张 RTX 5090（sm_120，32 GB，约 1.79 TB/s，有 FP4/FP8 tensor core），Xeon Gold 6530 14 vCPU，内存 cgroup 上限 64 GB，CUDA 13.0，驱动 595。

**权重**：Unsloth GGUF `UD-Q4_K_XL`（专家 K-quant 混合 Q4_K/Q5_K/Q6_K，主文件约 24 GB + engram 11.5 GB）和 `UD-IQ3_XXS`；官方 FP8 / BF16 safetensors 也可下载。

**实测基线**（单路，贪心，关思考，tok/s，code / prose）：
- llama.cpp `llama-bench` tg128：207（Q4_K_XL 与 IQ3_XXS 相同 → 不受带宽限制）
- llama-server：不开 MTP 172；MTP 深度 2 为 197 / 151
- Strata（社区 C++/CUDA 引擎，zb-stack 分支）：lookup 投机 253 / 239；MTP `--spec 4` **347 / 270**（当前最强）；预填充 16K 约 8,700 tok/s

**nsys 剖析**（每 token，不投机，Q4_K_XL）——详见 `C:\Users\lenovo\Qwen\docs\PROFILE-2026-12-04.md`：
- llama.cpp：约 2,420 个 kernel，GPU 忙碌 4.54 ms，平均 kernel 1.9 µs；`mul_mat_vec_q` 2.8 ms，`quantize_q8_1` 0.65 ms。
- Strata：约 1,080 个 kernel，忙碌 4.16 ms；稠密小 GEMV 1.39 ms（246 次）、**路由 top-k 0.65 ms（42 次，每次 15 µs）**、路由专家 0.74 ms、HC 门控 0.78 ms、GDN 0.41 ms、LM head（Q6_K）0.25 ms、QSA 0.12 ms（走 `attn_chunk_kernel_pre75` 旧路径）。
- 带宽下限估算：每 token 读约 1.6–1.8 GB → 约 0.95 ms → 约 1,000 tok/s（不投机）。

**用户已定的大方向（混合路线）**：以 Strata（本地源码 `D:\src\zb-strata`，zb-stack 分支，只读参考）和 llama.cpp 为正确性基准与预填充来源；自研部分只重写 decode 路径：自定义权重布局、整步 decode megakernel、全程在 GPU 内的 MTP 循环。目标：不投机 400+，开 MTP 600+。改模型（训练草稿头、NVFP4 QAT）暂不做。

可参考的仓库文档：`C:\Users\lenovo\Qwen\docs\PLAN.md`、`bench/BASELINES.md`、`docs/ref/strata_QWEN4_35B.md`。Strata 源码在 `D:\src\zb-strata\engine`（如 `engine/src/kernels/cuda`、`engine/src/qwen35`、`engine/src/spec`）。**只读，不要修改任何文件，除了你的输出文件。**

## 方案需要回答

1. **总体架构**：自研部分的边界（哪些复用 Strata/llama.cpp，例如预填充、GGUF 解析、分词、服务层），进程/语言/构建方式，与 Strata 预填充状态（KV、GDN 状态、HC 流、MTP 状态）如何交接。
2. **权重格式**：直接用 GGUF K-quant/IQ 还是离线重排？是否用 sm_120 原生 NVFP4/MXFP4/FP8（例如从官方 FP8/BF16 重新量化）？对精度（KLD/top-1）与带宽的影响。
3. **decode 执行模型**：逐 kernel + CUDA graph、分段融合、还是持久化 megakernel？megakernel 在动态 MoE 路由 + GDN 递归 + QSA top-k + 4 路 HC 下的可行性、同步方式（grid barrier / 原子计数器 / 生产者-消费者）、寄存器与共享内存预算、SM 分工。给出你的推荐和理由。
4. **各算子的具体策略与每 token 预算（µs）**：路由、专家 GEMV、共享专家、HC 门控、GDN 递归、QSA（索引器 + top-k + 稀疏注意力，NVFP4 KV）、engram 查表、LM head、采样。和上面剖析数据逐项对照，给出目标值。
5. **投机解码**：MTP 循环如何全程放在 GPU（草稿、验证 4 个位置的批量前向、拒绝采样、GDN/HC 状态回滚），验证步骤的批量化对 GEMV→小 GEMM 的影响；是否值得评估 DFlash2。给出预期接受长度与 tok/s。
6. **正确性方案**：逐层与 llama.cpp/Strata 对齐的方法、容差、测试集。
7. **里程碑**：分阶段，每阶段的交付物、可测的 tok/s 目标、预计工时（执行者是 AI 编码 agent + 云端 5090，人类只做决策）；第一个可测里程碑要尽量早。
8. **风险与回退**：最可能失败的地方，以及失败时退回什么。
9. **预期最终效果**：不投机与开 MTP 的 tok/s 区间，以及你对达成概率的判断。

## 输出

写一份中文 Markdown，约 2,500–4,500 字，结构按上面 9 点。数字要给出推导依据（字节数、带宽、调用次数）。写到你被指定的输出文件里，不要写别的文件。
