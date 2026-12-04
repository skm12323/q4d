# M1 进度（2026-12-04）

## 已完成
- **模型语义**：从 llama.cpp 参考实现整理成 [MODEL-SEMANTICS.md](MODEL-SEMANTICS.md)（HC、GDN、QSA/索引器、MoE、PLE、状态位置）。
- **朴素引擎**（`engine/src/q4d/`）：零拷贝权重视图、Q8_0/Q4_K/Q5_K/Q6_K/BF16/F16/F32 反量化 GEMV、HC/GDN/QSA/MoE/PLE/head 全部 kernel、单 token 前向、CUDA graph。
- **对齐工具** `q4d_diff`：
  - 自由运行 16 步：argmax 与 llama.cpp **16/16 一致**。
  - 逐层 teacher forcing + 仿真 llama 的 q8_1 激活：**40 层路由专家全部一致**，单层误差 1e-4–1e-2（QSA 稍高，来自 llama 的半精度注意力），最终 logits 相对误差 5.5e-3。
  - 自由运行时深层误差增大的原因已确认：是 MoE 近并列路由翻转的累积，不是语义错误。
- **端到端** `q4d_bench`：贪心生成连贯文本；**193 tok/s**（UD-Q4_K_XL，短上下文）。llama-server 不开 MTP 是 172，Strata 是 253。

## 速度演进
| 改动 | tok/s |
|---|---:|
| 朴素逐 kernel | 84 |
| + CUDA graph | 86（瓶颈不在发射） |
| + 按相位批量 GEMV、GDN 递归改 smem | 169 |
| + 长行 GEMV 分给多个 warp | 193 |

试过但没有收益、已回退：Q8_0 每 lane 一整块（2 字节非合并读取更慢）、K-quant 超块循环展开。

## 当前每 token 剖析（4.86 ms）
专家 gate/up 728 µs（0.64 TB/s）、GDN 投影 642 µs（1.26 TB/s）、HC up + 输出投影 621 µs、专家 down 423 µs、HC down_inject 398 µs（0.45 TB/s）、hc_norm 330 µs、LM head 258 µs（1.62 TB/s）、GDN 递归 235 µs、路由 136 µs、QSA 注意力 116 µs。

## M1 剩余
- 索引器（上下文 > 2,051 个 cell 时 QSA 才需要；当前朴素注意力上限 8,192 个 cell，且 ≤ 2,051 时精确）。
- ≥ 250 tok/s：hc_norm 融合进 down_inject、路由融合、K-quant GEMV 提效；或直接进入 M2 的 TMA + int8 IMMA 统一 GEMV（M0 实测带宽可到 1.59 TB/s）。
