# M2 进度（2026-12-05）

## 做了什么
| 改动 | tok/s（短上下文，UD-Q4_K_XL） |
|---|---:|
| M1 收尾 | 200.6 |
| PDL：所有 kernel 用 programmatic dependent launch，入口 griddepcontrol.wait / launch_dependents | 207 |
| 稠密 GEMV 在等待前把权重行预取进 L2 | 211 |
| HC 降维按 4 路拆 K（块数 ×4），hc_lo_ss 按固定顺序合并 | 215 |
| HC_MIX 后半合一（lo + 升维 GEMV + mix_out） | 213–215（kernel 时间省 ~320 µs，墙钟被 PDL 掩盖） |
| **int8 GEMV（gemv2，Codex 版）接入**：稠密/专家/输出投影/LM head；激活量化并进产出 kernel | **≈210**（与 FP32 持平，但批不变，M3 直接可用） |

- 统一 int8 GEMV 做了双实现（Claude `gemv8.cu` vs Codex `gemv2`），采用 Codex 版，对比见 [attempts/gemv2-comparison.md](attempts/gemv2-comparison.md)。
- 正确性：短上下文与 4.6K 长上下文自由运行 16/16；仿真路径逐层对照不变。

## 现在的瓶颈（不开 PDL 的真实 kernel 时间合计 4.46 ms，每 token 687 个 kernel）
专家 gate/up 682 µs、GDN 投影 652 µs、专家 down 452 µs、输出投影 376 µs、HC 降维 356 µs、HC_MIX 后半 309 µs、LM head 261 µs、QSA 投影 239 µs、GDN 递归 235 µs、QSA 注意力 151 µs、路由 137 µs。

## 判断
- Opus 方案估计"分段融合 + PDL（约 440 kernel/token）"能到 360–390。实测每个 kernel 有约 4–5 µs 的固定延迟（爬坡、等上游、收尾），单个 kernel 的融合或 GEMV 提效每次只能换来几个百分点；**T=1 的大幅提升要靠持久化 megakernel（M4）**，让一个常驻 kernel 在相位之间用计数器同步、跨相位预取权重（M0 实测带依赖屏障的流式读取可到 1.59 TB/s，约 512 tok/s 的权重流上限）。
- 批不变的 int8 GEMV 已就位，**M3（GPU 内 MTP 循环）现在可以开始**：按实测接受率，每轮产出 code 约 1.9–2.4、prose 约 1.6–1.8 个 token，而验证 T=2–4 行的 GEMV 只比 T=1 多约 15–30%。这是当前代价最小、收益最大的一步。
