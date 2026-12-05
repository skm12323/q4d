# 专家 GEMV 提速：Claude vs Codex（sol, high）对比（2026-12-05）

任务：`docs/m3/EXPERT-GEMV-TASK.md`。两版都保持与旧 gemv2 **逐位相同**（Claude 版用 bench 输出 dump + 整段生成文本比对；Codex 版 bench 的 `legacy bits OK`）。

## 计时口径
gemv2_bench 的 cold-L2 单次计时以约 2 µs 为粒度跳变，分辨不了这些小 kernel；新增 `stream` 模式：shard 内 16 层各一张 gate_up 表与 down 表、权重各不相同，
连续发射 50 轮，总时间 / (16×50) = 每层 gate_up + down 的稳态时间（含发射间隙）。

| 版本 | T=1 | T=2 | T=3 | T=4 |
|---|---|---|---|---|
| 旧 gemv2 | 27.0 µs | 28.7 | 31.5 | 36.3 |
| **Claude：逐行循环 4 行/warp + launch_bounds(256, 8)** | **22.8** | **24.8** | 30.7 | 35.8 |
| Codex：专家快路径（cp.async 搬权重进 smem，down 每 warp 3 行展开） | 26.6 | 29.2 | 32.4 | 38.2 |

## 关键发现
- 旧 kernel 受**延迟与驻留**限制，不是单 warp 在途字节：每个 warp 只算 352 B（down）一行，序言（定位 job → 读 mat_ids → 首次 DRAM 读）约 2–3 µs 占了大头；
  通用 kernel 的寄存器取所有路径最大值（48–64），驻留只有一半。
- 展开多行（预读 R 行）把寄存器推到 150–190，驻留崩掉，反而变慢；Codex 的 smem 暂存方案同样没有解决序言/驻留问题。
- 有效的是：每 warp **逐行循环**（不展开，寄存器不变）摊薄序言 + `__launch_bounds__(256, 8)` 压寄存器（sm_120 上实测 56–64）。
  不加 launch bound 的同一改动寄存器 72–128，T=1 216.9 tok/s；加了 220.7。
- smem 并行定位 job 单独加会把寄存器推到 80，单独用不划算（保留在最终版里，配合 launch bound 无害）。

## 端到端（采用 Claude 版，默认 `Q4D_RPW=4`、`Q4D_GEMV2_MINB=8`）
- T=1 decode：213 → **226.6 tok/s**（输出文本与旧版逐字节相同）。
- 投机（sub96kz 草稿头，n_gen 256，全部 SPEC == GREEDY）：d1 代码 **282.8**、散文 264.8、中文 250.9；d2 代码 270.0。

## 结论
采用 Claude 版。Codex 版保留在分支 `attempt/expert-gemv-sol`（正确，但无提速）；其 bench 新增的 `gate_up_union` / `down_union` / legacy 对照有价值，后续可移植。
