# 专家 GEMV v2（结构性重写）：Claude vs Codex（gpt-6.2 astra, medium）（2026-12-05）

任务：`docs/m3/EXPERT-GEMV-V2-TASK.md`（依据 `expert-gemv-ncu.md` 的 ncu 结论）。两版都与旧 gemv2 **逐位相同**（GEMV2_DUMP 比对 + 整段生成文本比对）。

## stream 模式，每层（16 层逐层连续发射）
| 版本 | 只含路由专家 T=1 | T=2 | T=4 | 含共享专家+门控 T=1 |
|---|---|---|---|---|
| 旧 gemv2（逐行循环 + PDL） | 21.2 µs | 23.7 | 34.7 | 22.2 |
| Claude：持久化网格 + TMA 多级流水（1 producer warp + 8–24 consumer warp，4–10 级） | 23.3–23.9 | 25.5–27.2 | 36.6–39.6 | — |
| **Codex：每 CTA 负责一个 job 的连续行段，TMA 双缓冲，qx 一次搬进 smem 复用** | **16.0** | **20.1** | **26.2** | 20.7 |

## 端到端（Codex 版默认开启）
- T=1 decode：230.2 → 232.5–234.2 tok/s（decode 的 gate_up 批里还有共享 Q8_0 专家与门控标量，这部分几乎没变快）。
- GPU 投机循环（sub96kz，全部 SPEC == GREEDY 且 GPU == GREEDY）：d1 代码 301.7 → **312.6**、散文 285.5 → **296.5**、中文 263 → **277.5**；d2 代码 **304.0**。

## 为什么 Claude 版没赢
持久化网格每 SM 一次 kernel 只分到 ~7 个 tile，流水进不了稳态；块数少（每 SM 1–2 块）导致并行度不足。
Codex 版按 SM 数给每个 job 分配多个 CTA，块多、每块只做双缓冲，并行度更高；qx 进 smem 也省了 L1 往返。

## 采用
合并 `attempt/expert-gemv-v2-astra`，默认开启（`Q4D_EXPERT_GEMV=0` 关闭）。Claude 版的两个提交已 revert（在 git 历史里）。
剩余：共享 Q8_0 专家 / 门控在新路径里的效率、T≥2 含共享专家时变慢（27.6 vs 24.8 µs），可作为下一轮。
