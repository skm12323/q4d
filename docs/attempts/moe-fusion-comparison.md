# MoE kernel 融合：Claude vs Codex（sol, high）（2026-12-05 深夜）

任务：`docs/m3/FUSION-TASK.md`。两版思路相同：gate/up 专家 kernel 的每个路由 CTA 在 smem 里重算 top-8（与 `k_router` 逐位相同，CTA 0 写回 ids/rw），
down 专家 kernel 直接从 gate/up 输出算 silu(g)*u 并量化成 q8_1（与 `k_swiglu` + `quant_warp_q8_1` 逐位相同）。Codex 版在发出权重搬运后、传输期间算 swiglu；Claude 版先算后搬。

## 结果（T=1 decode，输出均与融合前逐字节相同）
| 版本 | tok/s |
|---|---|
| 融合前（f55b7dd） | 232.4 / 232.7 |
| Codex 融合 | 231.7 / 229.7 |
| Claude 融合（在类型扩展之后测，对照为同一构建关融合） | 231.6 / 236.4 vs 235.1 / 234.4 |

nsys：融合后每步 kernel 数 670 → 630，但跨度 3995 → 4007 µs；融合进去的专家 kernel 平均 11.9 → 19.0 µs。
**结论：在 PDL 下 kernel 交接已经很便宜，每个 kernel 的时间主要是它自己串行的工作延迟；把路由 / swiglu 挪进专家 kernel 只是把延迟换个位置。**
之前"每个 kernel ~3 µs 交接"的模型不成立。融合保留为 `Q4D_FUSE=1`，默认关。

## 顺带发现并修复：专家 v2 kernel 只覆盖了一半的层
UD-Q4_K_XL 各层专家格式不同：16 层 Q4_K/Q4_K/Q5_K，16 层 Q5_K/Q5_K/Q6_K，8 层 Q4_K/Q4_K/Q6_K（gate/up/down）。
原 plan 只接受 Q4_K gate/up 与 Q5_K down，80 个专家批里只有 40 个走新 kernel。扩到 Q5_K gate/up（行 1408B）与 Q6_K down（行 420B，tile 取 4 的倍数满足 16B 对齐）后：
- T=1 decode 230 → **236–238 tok/s**（输出与旧路径逐字节相同）；
- GPU 投机循环 d1：代码 312.6 → **327.6–334.1**、散文 296.5 → **309.1**、中文 277.5 → **289.1**（全部 SPEC == GREEDY、GPU == GREEDY）。
