# M1 进度（2026-12-04 → 12-05，M1 收尾）

## 已完成
- **模型语义**：从 llama.cpp 参考实现整理成 [MODEL-SEMANTICS.md](MODEL-SEMANTICS.md)（HC、GDN、QSA/索引器、MoE、PLE、状态位置）。
- **朴素引擎**（`engine/src/q4d/`）：零拷贝权重视图、Q8_0/Q4_K/Q5_K/Q6_K/BF16/F16/F32 反量化 GEMV、HC/GDN/QSA/MoE/PLE/head 全部 kernel、单 token 前向、CUDA graph。
- **对齐工具** `q4d_diff`：
  - 自由运行 16 步：argmax 与 llama.cpp **16/16 一致**。
  - 逐层 teacher forcing + 仿真 llama 的 q8_1 激活：**40 层路由专家全部一致**，单层误差 1e-4–1e-2（QSA 稍高，来自 llama 的半精度注意力），最终 logits 相对误差 5.5e-3。
  - 自由运行时深层误差增大的原因已确认：是 MoE 近并列路由翻转的累积，不是语义错误。
- **索引器**（上下文 > 2,051 时 QSA 的选块）：池化键、块打分、top-512 双调排序选块，注意力只遍历选中的 cell（≤ 2,051 个）。4,593 token 上下文（1,148 个块）下自由运行 16/16 一致，逐层对照 QSA 误差与短上下文同量级。支持到约 16K 上下文（排序上限）。
- **端到端** `q4d_bench`：贪心生成连贯文本；**200.6 tok/s**（UD-Q4_K_XL，短上下文）。llama-server 不开 MTP 是 172，Strata 是 253。

## 速度演进
| 改动 | tok/s |
|---|---:|
| 朴素逐 kernel | 84 |
| + CUDA graph | 86（瓶颈不在发射） |
| + 按相位批量 GEMV、GDN 递归改 smem | 169 |
| + 长行 GEMV 分给多个 warp | 193 |
| + HC 归一化按路缩放并进降维 GEMV（产出 R 的 kernel 顺带写 R·w 与平方和分片）、MoE 汇总并进 HC combine、GDN 前处理三合一 | 200.6 |

试过但没有收益、已回退：Q8_0 每 lane 一整块（2 字节非合并读取更慢）、K-quant 超块循环展开、在 smem 里物化 GEMV 输入（HC 降维 5 → 17 µs）。Q4_K/Q5_K 改成 32 位读取 + float4 激活：结果正确、速度持平，保留。

## 收尾时的每 token 剖析（kernel 4.70 ms，约 848 个 kernel，GPU 忙碌占墙钟 79%）
HC 升维 + 输出投影 674 µs、GDN 投影 658 µs、专家 gate/up 657 µs、HC 降维 472 µs（0.38 TB/s）、专家 down 458 µs、LM head 268 µs、GDN 递归 234 µs、QSA 投影 224 µs、QSA 注意力 148 µs、路由 137 µs，其余是 HC/门控小 kernel。

## 结论与移交 M2
- M1 的正确性目标全部完成（短/长上下文、逐层对齐、路由一致）。
- 速度停在 200 tok/s，没到 250。剩下的瓶颈是"约 850 个串行小 kernel × 平均 5.5 µs + 约 0.85 ms 的 kernel 间隙"，单个小 kernel 的融合每次只省几十 µs。这正是 M2 的内容：PDL 重叠相邻 kernel、按相位大融合、TMA + int8 IMMA 统一 GEMV（M0 实测带宽 1.59 TB/s）。
