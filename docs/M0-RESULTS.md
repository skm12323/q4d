# M0 结果（2026-12-04）

## 1. 带宽微基准（`engine/microbench/bw_stream.cu`，真实 UD-Q4_K_XL 权重，GGUF 原始布局）

一个 token 的读取集：1,720 段、462 个依赖相位、3.106 GB（`tools/weight_manifest.py`，专家每层随机 8 个）。整份 shard1（24.7 GB）放在显存里，按执行顺序流式读取。

| 读法 | 有效带宽 | 每 token 时间 | 等效上限 |
|---|---:|---:|---:|
| LSU 向量读，不同步（340 CTA × 512 线程） | 1.57 TB/s | 1.98 ms | 504 tok/s |
| LSU + 每相位全网格屏障（无跨相位预取） | 1.12 TB/s | 2.78 ms | 360 tok/s |
| TMA 环（16 KB × 4），不同步 | **1.69 TB/s（峰值的 94.5%）** | 1.84 ms | 545 tok/s |
| TMA 环 + 每相位屏障，producer 跨相位预取（16 KB × 4） | 1.43 TB/s | 2.18 ms | 459 tok/s |
| **TMA 环 + 每相位屏障（8 KB × 8）** | **1.59 TB/s** | **1.95 ms** | **512 tok/s** |

结论：
- **M0 门槛（≥1.55 TB/s）通过**，目标不需要下调。
- 跨相位预取值得约 150 tok/s 的上限（360 → 512），这正是 megakernel 的价值所在。
- 块要小（8 KB）：小相位（HC 每段 4.5 MB、路由 2 MB）在 170 个 SM 上分得更均匀，屏障前的长尾更短。
- 计算、激活、状态读写还没计入，这只是权重流的天花板。

## 2. 路由 A/B（Strata，启用已有的逐位一致快路由 kernel）

Strata 的 `router_top10_kernel`（FP64 exp、单线程 double 求和，每次约 15 µs）在 CUDA 上一直走慢路径；仓库里已有一个为 AMD 写的、逐位一致的快 kernel，只是被 `#if defined(__HIPCC__)` 关在 CUDA 之外。分支 `zb-router-fast` 把它放开（2 行改动）。

| 纯 decode（`--spec 2`，lookup 关，无 MTP），UD-Q4_K_XL | code | prose |
|---|---:|---:|
| 原版 | 252.9 | 241.5 |
| 快路由 | **274.9（+8.7%）** | **258.0（+6.8%）** |

输出逐字节相同（`bench/strata_ab.sh`）。这也说明：每 token 去掉约 0.3–0.4 ms 的纯开销，就是 +7–9%。

## 3. libllama 零拷贝探针（`engine/tools/q4d_probe.cpp`）

- 加载后 880 个张量在 CUDA0（23.83 GB），engram 与 token_embd 留在 CPU（11.81 GB）。
- 抽查 7 个张量（Q8_0 / Q4_K / Q5_K / Q6_K / F32，含专家、HC、路由、head）：**显存字节与 GGUF 文件逐字节相同**，llama.cpp 不重排 → 自研 decode 可以直接读 `tensor->data`。
- 预填充后可直接拿到：GDN 状态 `s_l`（FP32，32×128×128）、conv 历史 `r_l`（FP32，3×8192）、10 层 QSA KV（F16，`[512, n_ctx]`，`v_trans=0`），全部是设备指针。
- KV 的 `layers` 是私有成员，探针用 `#define private public` 访问；正式引擎要在固定的 llama.cpp commit 上写一个薄访问层。
- **MTP 层（blk.40）的 KV 不在主 context 里**，主预填充也不会填它。llama.cpp 的做法是：主 context 输出 `h_nextn`，再单独对 MTP context 做"注入"预填充。自研引擎需要在预填充后自己补一次 MTP 追赶（Opus 方案的预案）。

## 4. Strata 草稿步读整张 head：核实成立

Strata 开 MTP 时，完整的 Q6_K head kernel（417 MB）每 token 调用约 1.5 次、366 µs/token。如果只有验证用到 head，这个数应 <1。所以草稿步也在读整张 head，子词表草稿头每次能省约 0.2 ms。

## 5. MTP 接受率（llama-server，贪心，每类 1 个提示 × 5 次，样本小）

| | d=1 接受率 | E | d=2 接受率 | E |
|---|---:|---:|---:|---:|
| code（Q4_K_XL / IQ3_XXS） | 0.92 | 1.92 | 0.67–0.72 | 2.34–2.44 |
| prose（同上） | 0.61 | 1.61 | 0.38–0.39 | 1.76–1.78 |

code 与 COMPARISON.md 的修正值（d=2 时 E≈2.36）吻合；**prose 比所有假设都低**。按 Opus 的周期模型：
- code，d=2：2.34 / 3.06 ms → 理想约 765，留余量约 **650 tok/s**
- prose，d=1：1.61 / 2.66 ms → 理想约 605，留余量约 **515 tok/s**（d=2 反而更差）

→ 散文 600+ 靠内置 MTP 基本做不到，需要更好的草稿模型（DFlash2，或暂缓的"训练草稿头"）。M3 要用更多类别（中文、agent、长文）重测。

## M0 结论

- 带宽门槛通过（TMA 1.69 TB/s；带依赖屏障 1.59 TB/s），目标不用下调。
- 零拷贝读 llama.cpp 权重和状态：可行，已验证。
- 预期修正：不投机约 400–440；开 MTP code 约 650、prose 约 500–520。
