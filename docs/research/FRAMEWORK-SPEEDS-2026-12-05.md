# Qwen4-35B-A3B 各推理框架速度调研（截至 2026-12-05）

> 口径说明：除"本项目实测"外，所有数字均来自公开来源（GitHub PR/issue、官方指南、社区仓库），**提示词、KV 精度、思考档位、功耗、量化各不相同，不能直接横比**，只看量级。
> 单路贪心解码（batch 1）为主；"MTP / spec"= 投机解码；"关草稿"= 不投机。

## 1. 单张 RTX 5090（32 GB）单路解码

| 引擎 | 状态 | 量化 | 投机 | 场景 | 解码 tok/s | 来源 |
|---|---|---|---|---|---|---|
| **本项目 q4d** | 自研 | UD-Q4_K_XL | 关 | 散文 | **~237** | 本项目实测（`q4d_bench`） |
| **本项目 q4d（GPU 常驻投机）** | 自研 | UD-Q4_K_XL | MTP d1 + 96K 草稿词表 | 代码 / 英文散文 / 中文 | **327–334 / 309 / 289** | 本项目实测（`q4d_spec`，全部 == 贪心） |
| llama.cpp（本项目实测） | 主线 | UD-Q4_K_XL | 关 / MTP d2 | 代码 / 散文 | 172.6 / 171.7；196.9 / 151.3 | `bench/BASELINES.md` |
| llama.cpp（Unsloth 指南） | 主线 | UD-Q4_K_XL | 关 / n-max 1 / n-max 3 | 代码 / 散文 | 174.9 / 168.6；224.0 / 205.3；221.2 / 174.9 | [Unsloth](https://unsloth.ai/docs/models/qwen4) |
| llama.cpp b12973 | 主线 | UD-Q4_K_M | 关 / MTP | — | 187.5–190.2；219.9 / 207.3 | [Basalt PR #1258](https://github.com/jesdga95/basalt/pull/1258) |
| Strata（本项目实测，PR #7774 头） | PR | UD-Q4_K_XL | MTP | 代码 / 散文 | 346.6 / 270.2 | `bench/BASELINES.md` |
| **Strata main（f73230dbd）** | 主线 | UD-Q4_K_XL | `--spec 5 --spec-min-p 0.5`（MTP） | 未注明（tokens-file） | **393.7** | [Strata #8058](https://github.com/Niko1221/Strata/issues/8058) |
| Strata main + 12 个性能 PR | PR 堆叠 | UD-Q4_K_XL | 同上 | 同上 | **441.0**（贪心逐位一致 3/3） | 同上 |
| Strata 堆叠 + 英文草稿词表 + HC_Q8 + SPEC_COST | 实验开关 | UD-Q4_K_XL | 同上 | 英文 | **500.1** | 同上 |
| Strata（同表其他量化） | PR 堆叠 | UD-IQ2_XXS / UD-IQ4_XS / UD-Q5_K_XL | 同上 | — | 605 / 458 / 437（IQ2_XXS + 草稿词表 681） | 同上 |
| Strata v0.2.27 | 发布版 | AD-Q6_K + Q8_0 MTP | MTP | 短聊天 / agent | 306.6 / 338.9 | [Strata #7940](https://github.com/Niko1221/Strata/issues/7940) |
| **Basalt**（400 W，int8 KV） | PR #1263 | NVFP4 pack | MTP 开 | 对话 / 结构化 / 散文 | **454 / 645 / 396** | [Basalt PR #1263](https://github.com/jesdga95/basalt/pull/1263) |
| Basalt | 同上 | NVFP4 | 关草稿 | 对话 / 结构化 / 散文 | 308 / 313 / 305 | 同上 |
| Basalt | 同上 | NVFP4 | DFlash2 | 对话 / 结构化 / 散文 | 386 / 398 / 309 | 同上 |
| Basalt（社区复测） | 同上 | NVFP4 | MTP 8 | 9.2K 输入 | 294.1 | [kutaelee/qwen4-5090-dual-track](https://github.com/kutaelee/qwen4-5090-dual-track) |
| Basalt（社区复测） | 同上 | UD-Q6_K（转换包） | 关 | 200K 输入的回复 | 216.9–241.0 | 同上 |
| SGLang | cookbook | NVFP4 | NEXTN MTP | 8K 入 / 1K 出，端到端 | 248.7 | [vocal.media 转述](https://vocal.media/01/qwen4-35b-a3b-runs-on-an-rtx-5090-at-512-tokens-per-second-heres-how) |
| SGLang | 展示 | NVFP4 | DFlash2，**模拟接受长度 4.5** | 8K 入 / 1K 出 | 512.1（非真实接受率，峰值） | 同上 |
| vLLM | — | — | — | — | 未找到单张 5090 数据 | — |
| ExLlamaV3 / TensorRT-LLM / ik_llama.cpp | — | — | — | — | 未找到 Qwen4 数据 | — |

## 2. 其他硬件（量级参考）

| 硬件 | 引擎 | 量化 / 条件 | 解码 tok/s | 来源 |
|---|---|---|---|---|
| RTX 4090 24GB | Strata PR 头 | MTP | 257.5 | [Thomas Wilde](https://thomaswildetech.com/blog/2026-12-04/qwen4-35b-a3b-first-numbers/) |
| RTX 4090 24GB | llama.cpp | Q4_K_XL，无 MTP / MTP 1 | 140–158 / ~178 | [X @analogalok](https://x.com/analogalok/status/2128716007061807409)、[computingforgeeks](https://computingforgeeks.com/run-qwen4-35b-a3b-locally/) |
| RTX 4090 24GB | Ollama 默认 | 32K 上下文 | ~21（专家溢出） | [computingforgeeks](https://computingforgeeks.com/run-qwen4-35b-a3b-locally/) |
| RTX 3090 24GB | llama.cpp / FreeToken | UD-IQ4_XS，基线 / MTP / fused MTP | 109.6 / 147.6 / 198.0 | [UnsignedChad](https://github.com/UnsignedChad/qwen4-freetoken-mtp) |
| 2× RTX 3090 | vLLM TP2 | W4A16，基线 / overlay | 180–203 / 274–343 | [lulakien](https://github.com/lulakien/qwen4-35b-a3b-2x3090) |
| RTX 5090 Laptop 24GB | llama.cpp | UD-IQ4_XS + MTP1 | 84–157 | [lifeidle 自测](https://github.com/lifeidle/Qwen4-35B-A3B-5090-Laptop-24GB) |
| RTX 5060 Ti 16GB | Basalt | NVFP4 + MTP，6 GiB 专家在内存 | 对话 124 / 结构化 200 / 散文 130 | [Basalt PR #1263](https://github.com/jesdga95/basalt/pull/1263) |
| RTX 5080 16GB | llama.cpp | UD-IQ2_XXS，128K | ~120 | [Jfish123](https://huggingface.co/Jfish123/Qwen4-35B-A3B-Smart-16GB-GGUF) |
| 1–3× V100 16GB | Strata | UD-Q4_K_M | 77.8–104.3 | [Strata PR #7774](https://github.com/Niko1221/Strata/pull/7774) |
| Mac M5 Ultra 96GB | Strata Metal | UD-IQ4_XS，无 / 有 MTP | ~150 / 147–230 | 同上（评论） |
| Mac M5 Max 128GB | MLX / llama.cpp | MLX 4-bit / UD-Q4_K_XL MTP | 69–75 / 91–118 | [Unsloth](https://unsloth.ai/docs/models/qwen4) |
| B200 | llama.cpp | UD-IQ4_XS tg128 | 172.3 | [Unsloth](https://unsloth.ai/docs/models/qwen4) |
| MI355X | TokenSpeed / SGLang | MXFP4 / BF16+EAGLE | 673 / 494.3 | [lifeidle 矩阵](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks/blob/main/BENCHMARKS.md) |

长上下文与并发（5090）：Basalt NVFP4 200K 输入首 token 11–12 s、预填充 ~16.4K tok/s、回复 242 tok/s；500K 输入 33 s 召回正确；
llama.cpp UD-Q6_K 200K 首 token 94 s、回复 68.9 tok/s（[kutaelee](https://github.com/kutaelee/qwen4-5090-dual-track)）。Basalt 并发 1/8/32/64 路聚合 417 / 924 / 1278 / 1281 tok/s。

## 3. 和本项目的对比与启示

| 维度 | 本项目 | 最强对手 | 差距 |
|---|---|---|---|
| 关草稿单步（同类量化） | 237（Q4_K_XL，~3.1 GB/token） | Basalt 305–313（NVFP4，~2.3 GB/token） | 每 token 读的字节少 ~26%；剩余差距在 HC 读 / GDN 等 kernel 延迟 |
| 投机（同一量化 UD-Q4_K_XL） | 代码 334 / 英文散文 309（MTP d1） | Strata main 394 → 堆叠 441 → 草稿词表 500 | 约 1.3–1.5×；其测试文本未知 |
| 投机（NVFP4） | — | Basalt 对话 454 / 散文 396 / 结构化 645 | — |

1. **最大的差距在投机深度**：Strata 用 `--spec 5 --spec-min-p 0.5`（按草稿概率自适应截断，最多 5 步），Basalt MTP 结构化每窗口 3.7 token。我们只有 d1 划算，因为 verify(T=3) 7.9 ms 对单步 4.2 ms 太贵。
   → 先压 verify 每多一行的边际成本，再做按草稿置信度自适应深度。
2. **Basalt 的剖析和我们的结论一致**：单路瓶颈是延迟链而不是带宽（关草稿时是底线的 3.2 倍）。它见效的做法是 **HC 降维/升维融合读**（单次 9–12 µs，其中 DRAM 取权重 1.3 µs）和**每个 GDN 层一个持久化 kernel**（关草稿 275 → 319 tok/s）。这两项正是我们剩下最大的块（HC split + up_mix、GDN 三连 kernel）。
3. **草稿词表**三家都在用（Strata `--mtp-draft-vocab`、Basalt 的 draft vocabulary、我们的 sub96kz），都是只算子集行、全词表验证。
4. **NVFP4** 把每 token 读的字节从 ~3.1 GB 降到 ~2.3 GB（KLD 0.020–0.023，比 UD-Q4_K_XL 的 0.0375 还低），是我们规划里 deferred 的"NVFP4 QAT"之外更便宜的路线：5090 原生支持 FP4，可以考虑直接用现成 NVFP4 pack。
5. SGLang 的 512 tok/s 是模拟接受长度，不代表真实；它的真实 MTP 数字（248.7 端到端）低于 Strata / Basalt / 本项目。

## 4. NVFP4 是否比 UD-Q4_K_XL 更划算？（已更正，见下）

**更正（同日）**：之前把 Basalt 少读的字节归因于"稠密层压到 FP4"，这是错的。Basalt PR #1263 的格式表：
路由专家 NVFP4（来自 RadixArk 的 ModelOpt 校准检查点）；稠密投影 Q6_K / Q8_0；路由器、GDN α/β、indexer BF16；HC int8；n-gram 表 / 输出头 / 嵌入 Q8_0。

- **NVFP4 与 Q4_K 码率相同**：都是 4.5 bit/权重（NVFP4 64 元素 36 B；Q4_K 256 元素 144 B）。格式本身并不更小。
- Basalt 每 token 2.3 GB vs 我们 3.11 GB，差别来自：稠密投影 Q6_K（UD 是 Q8_0）、专家统一 4.5 bit（UD 部分层用 Q5_K/Q6_K），以及若干小项。
- Basalt 的 KLD（对 transformers BF16，28 段文本）：RadixArk NVFP4 专家 0.0196、自己从 BF16 量化 0.0230；Unsloth 报 UD-Q4_K_XL 0.0375（另一套测法）——不可直接比。
- 真正的问题是：**同样 4.5 bit 下，校准 NVFP4 是否比带 imatrix 的 Q4_K 质量更好**；以及稠密 Q8_0 → Q6_K 掉多少。需要同口径实测（计划：llama.cpp `llama-perplexity --kl-divergence`，同一 BF16 参考、同一语料、所有模型共用同一张 PLE 表）。
- llama.cpp 已原生支持 `GGML_TYPE_NVFP4`（64 元素块 = 4 个 UE4M3 尺度 + 32 B E2M1）并通过 `<张量>.scale` 伴随张量支持每张量全局尺度，可把 RadixArk 的 ModelOpt 专家无损重打包进 GGUF。

## 5. 同口径实测：Strata 最新主线 vs 本项目（2026-12-05 晚，本项目服务器）

条件：同一张 RTX 5090、同一 UD-Q4_K_XL、同三条提示（`bench/server_decode.py`：ISO-8601 代码、港口散文、中文江南），贪心、关思考、每条 256 token、5 次取中位数，每次都生成满 256 token。
Strata 用 v0.2.28（f60fcb3）按主线新配方重做的 pack（trunk GGUF + `iq_pack.py --compat-bf16`），参数取自 #8058：`--spec 5 --spec-min-p 0.5 --pcie-frac 0 --kv fp16`。
本项目：GPU 常驻循环、MTP 深度 1、96K 草稿词表（`q4d_spec`，全部 == 贪心）。

| 引擎 | 代码 | 英文散文 | 中文 |
|---|---|---|---|
| **Strata 主线** | **456.2** | **336.8** | **336.0** |
| Strata 主线 + 英文草稿词表 + `STRATA_HC_Q8=1 STRATA_SPEC_COST=1` | **494.4** | **365.0** | 285.3（英文词表伤中文） |
| 本项目 GPU 循环 d1 | 323.5 | 294.0 | 294.2 |
| 本项目 GPU 循环 d2 | 304.3 | 249.3 | 254.2 |
| 本项目不投机 | ~245 | ~246 | ~247 |

- Strata 领先：代码 +41%（+53% 用草稿词表），散文 / 中文 +14%。#8058 报的 441 / 500 与我们复测的 456 / 494（代码）一致。
- 差距来源：Strata 能在深度 5 下按草稿概率截断，验证多行的边际成本低；我们 verify(T=2) 已 5.9 ms、T=3 7.9 ms（单步 4.2 ms），所以只有 d1 划算。
- 注意：Strata 的 HC 权重被转成 BF16（`--compat-bf16`，0.65 GiB）——它默认按 BF16 读 HC，`STRATA_HC_Q8=1` 才走 Q8 kernel。
- 结果文件：`bench/results/2026-12-05-strata-main-f60fcb3-UD-Q4_K_XL-{base,draftvocab}.json`。

## 6. 复测（2026-12-06，M4 P2b 之后）

完整表格见 `docs/M4-STATUS-2026-12-06.md` §2。标准 3 条（代码 / 英文 / 中文，tok/s）：
- **本项目默认**（微调 MTP + 自适应深度）：401.9 / 351.6 / 354.9；
- Strata 主线 209be8e：453.0 / 335.0 / 335.5；
- Strata + 英文草稿词表：498.4 / 388.5 / 286.1；
- llama.cpp 4f96610，最好的配置（MTP 2 步）：190.2 / 136.5 / 140.3。

注意：Strata 主线需要重新生成 trunk40 GGUF（之前清理磁盘时删了），pack 沿用 12-05 的那份，可以正常加载。
