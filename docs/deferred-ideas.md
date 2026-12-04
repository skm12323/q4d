# 暂缓的改模型方案（2026-12-04 记录，后续再评估）

这两条超出"写推理框架"的范围，需要训练资源，但收益与 kernel 优化相乘，潜力可能更大。

## 1. 训练更高接受率的草稿头
- 现状：内置 MTP 头接受率约 0.89（深度 1）/ 0.68（深度 2）/ 0.48–0.51（深度 3），深度 3+ 反而变慢。
- 思路：在目标领域（代码/agent）数据上蒸馏或微调 MTP 头，或换成树状草稿（EAGLE 类）；提高深层接受率后，深度 3–4 才有意义。
- 依赖：自研引擎的 GPU 内 MTP 循环先就位，才能吃到收益。

## 2. 面向本模型的 NVFP4 量化感知微调
- 思路：对路由专家做 NVFP4 QAT/QAD（Strata 已有针对 qwen35moe 的 NVFP4-QAD RFC #3738 可参考），在 sm_120 上直接用 FP4 tensor core，进一步压低每 token 读取字节数。
- 风险：需要校准/训练数据与较多 GPU 时间；需用 KLD、top-1、任务集评估质量损失。
- 2026-12-04: third-party DFlash2 drafter exists: RadixArk/Qwen4-35B-A3B-Dflash2 (395M, 5 GQA layers); Strata engine port blocked on geometry (see docs/ref/strata_QWEN4_35B.md §11/§13).
