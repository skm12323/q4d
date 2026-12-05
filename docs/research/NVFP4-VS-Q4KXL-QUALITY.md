# NVFP4 vs UD-Q4_K_XL：同口径质量实测（2026-12-06）

## 方法
- 工具：llama.cpp `llama-perplexity --kl-divergence`，参考 = **BF16 主干**（Unsloth BF16 GGUF shard 1-2），ctx 2048。
- 语料：本机文本，中文 24.1K / 英文 30.0K / 代码 24.7K token（`~/quality/{zh,en,code}.txt`）。参考 PPL：中 7.39、英 3.50、代码 1.53。
- 所有模型共用同一张 PLE 表（UD-Q4_K_XL 的 IQ4_NL 表；BF16 的 shard 3 用 `tools/make_split_shard.py` 做替身），只比较主干量化差别。
- NVFP4 专家：RadixArk/Qwen4-35B-A3B-NVFP4（ModelOpt 0.48，local_hessian 校准）用 `tools/nvfp4_repack.py` 无损重打包进 GGUF
  （ggml 反量化与 ModelOpt 公式逐位相同；打包顺序用 BF16 原权重核对：低 4 位在前时相对误差 8.4–9.1%，反之 141%）。
  每专家全局尺度用 `<张量>.scale` 伴随张量。
- **llama.cpp 对 NVFP4 默认走 W4A4**（激活也动态量化到 4 bit）；评测时写 `general.tensor_extra.prec_a4=false`，即只量化权重（与本项目引擎 int8 激活一致）。
- 流水线：`bench/quality/qeval.sh`（prep / ref / eval）。

## 结果（KLD 越低越好；top-1 = 与 BF16 的首位一致率）

| 变体（专家 / 稠密层） | 专家码率 | KLD 中 | KLD 英 | KLD 代码 | top-1 中/英/代码 (%) | PPL 比 中/英/代码 |
|---|---|---|---|---|---|---|
| **UD-Q4_K_XL**（Q4_K/Q5_K/Q6_K + imatrix / Q8_0） | ~5.2 bpw | **0.0435** | **0.0505** | **0.0160** | 90.2 / 93.3 / 97.6 | 1.004 / 1.005 / 1.002 |
| `basalt_q4k`：Q4_K 无 imatrix / Q6_K | 4.5 | 0.0587 | 0.0843 | 0.0297 | 89.1 / 91.9 / 96.8 | 1.011 / 1.009 / 0.999 |
| `basalt_nv`：RadixArk 校准 NVFP4 / Q6_K | 4.5 | 0.0639 | 0.0969 | 0.0328 | 88.8 / 91.6 / 96.6 | 1.003 / 1.015 / 1.007 |
| `q4kxl_nv`：RadixArk 校准 NVFP4 / 同 UD | 4.5 | 0.0619 | 0.0906 | 0.0314 | 88.9 / 91.1 / 96.7 | 0.997 / 1.015 / 1.008 |
| `basalt_rtn`：未校准 NVFP4（ModelOpt max 标定）/ Q6_K | 4.5 | 0.0709 | 0.1148 | 0.0417 | 87.6 / 90.6 / 96.2 | 1.008 / 1.027 / 1.004 |
| （参考）`q4kxl_nv` 用 llama.cpp 默认 W4A4 推理 | 4.5 | 0.0863 | 0.1354 | 0.0485 | 86.7 / 89.7 / 96.0 | 1.013 / 1.029 / 1.015 |

`basalt_*` = 仿 Basalt pack 的其余张量：稠密投影 Q6_K、HC / 输出头 / 嵌入 Q8_0、路由器 / GDN α,β / indexer BF16。

## 结论
1. **同为 4.5 bit、其余张量完全相同时，Q4_K 专家（即使不带 imatrix）比校准 NVFP4 好**：KLD 低 8–13%；比未校准 NVFP4 低 17–29%。
   NVFP4 在只量化权重的设定下**没有质量优势**；它的价值在硬件（Blackwell FP4 tensor core 做 prefill / 批量），不在单路 decode 的质量。
2. 校准对 NVFP4 有效：local_hessian 比 max 标定 KLD 低 10–21%。
3. W4A4（FP4 激活）再掉一截：KLD 比 W4A16 高 ~40–50%。走 FP4 tensor core 的引擎（Basalt / SGLang 的 NVFP4 MMA）要付这个代价。
4. 稠密层 Q8_0 → Q6_K 影响小（同为 NVFP4 专家：KLD +3–7%）。
5. UD-Q4_K_XL 最好，代价是专家平均 ~5.2 bpw（每 token 专家 0.67 GB vs 4.5 bpw 的 0.57 GB）。
6. Basalt 报的 0.0196 来自它自己的测法（transformers BF16 参考、28 段文本），与本表不可比；本表在同一口径下没有复现"NVFP4 更好"。

## 对本项目的含义
- **不需要为了质量去做 NVFP4 kernel。** 若要用更少字节换速度，`basalt_q4k` 这类"专家 Q4_K + 稠密 Q6_K"在同字节下质量优于 NVFP4，
  且本项目已有 Q4_K / Q6_K kernel（再加 imatrix 会更好）。代价：KLD 从 0.044/0.051/0.016 升到约 0.059/0.084/0.030。
- 是否值得用这点质量换 ~25% 的字节，取决于速度收益；本项目单步受延迟链限制，少读字节不会按比例变快。
