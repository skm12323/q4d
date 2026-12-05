# 任务：MoE kernel 融合（减少串行 kernel 数）

只写代码，不要连接服务器（这里没有 GPU，编译与测试由我在 RTX 5090 上做）。在你的 git worktree 里完成，回复里列出改动文件、设计与我要跑的命令。

## 背景
- T=1 decode 每步 670 个串行 kernel，GPU 不空闲（PDL），跨度 4.05 ms，带宽下限 ~1.95 ms；差距主要是 kernel 之间的依赖交接（每个 ~3 µs）。见 `docs/M3-PROGRESS.md`。
- 每层 MoE 的 T=1 序列（`engine/src/q4d/decode.cpp` 的 `Decoder::layer`）：`gate_inp` FP32 GEMV → `router_top8`（`k_router`）→ gate/up 专家批
  （`gemv2_expert_batch`，`k_expert_gemv<T,false>`，`gemv.cu`）→ `swiglu`（`k_swiglu`，同时量化成 q8_1）→ down 专家批（`k_expert_gemv<T,true>`）→ `hc_combine_ss`。
- verify（`decode_verify.cpp`）：多行 router → `moe_union` → 并集 gate/up → swiglu（并集缓冲）→ 并集 down → `moe_gather`。MTP（`mtp.cpp`）与 T=1 同结构。

## 要求
1. **路由融进 gate/up**（T=1 decode 与 MTP）：去掉 `router_top8` 这个 kernel。gate/up 专家 kernel 的每个路由 CTA 自己从 `gate_inp` 的 256 个 logits 算 softmax + top-8
   （与 `k_router` **完全相同的算法与归约顺序**，块 256 线程），用到的专家号直接用；由一个 CTA 把 ids / 归一化权重写到全局（down 的 `mat_ids` / `y_scale`、`hc_combine_ss` 要用）。
   注意 PDL：logits 在 wait 之后读；写 ids/rw 的 CTA 与读它们的下游 kernel 之间靠 kernel 边界保证可见。
2. **swiglu 融进 down**（T=1、verify 并集、MTP）：去掉 `swiglu` kernel。down 专家 kernel 直接从 gate/up 的 FP32 输出算 `silu(g)*u` 并按 32 元素块量化成 q8_1 放进 smem
   （与 `k_swiglu` + `quant_warp_q8_1` **逐位相同**），代替现在从全局搬 `qx`。共享专家（Q8_0 down）同理。需要的额外指针（g/u 的地址与列跨度）可加进 `Gemv2Args` 或 plan。
3. **逐位一致（硬性）**：decode 输出与现在逐位相同；verify 每行与 T=1 逐位相同（投机输出 == 贪心）。`silu` / `block_sum` / `block_max` / `quant_warp_q8_1` 在 `kernels.cu`，
   跨编译单元复用时必须保证完全相同的运算序列。
4. 保持 `Q4D_EXPERT_GEMV=0` 回退路径可用（回退时走原来的独立 kernel）。
5. 若有余力（可选）：GDN 的 `gdn_pre` + `gdn_recur` + `gdn_out_norm` 合并，或 `hc_combine_ss` 与下一个 HC 降维合并；同样要求逐位一致。
6. 代码风格与现有文件一致（中文注释简洁，说明设计取舍）。

## 验证（我来跑）
`q4d_bench`（T=1 tok/s，输出文本与改动前逐字节相同）、`q4d_spec`（`SPEC == GREEDY`、`GPU == GREEDY`，d1–d3）、`gemv2_bench`（down/gate_up 的 bits）。
回复里给出这些命令，以及你预期每层省下多少 µs。
