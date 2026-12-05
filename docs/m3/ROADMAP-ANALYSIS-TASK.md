# 任务：为自研 Qwen4-35B-A3B decode 引擎制定后续优化路线（只做分析，不写代码）

你在这个仓库的 worktree 里，可以读全部代码与文档，但**不要改代码**，也不能连服务器。产出一份中文分析报告（直接作为你的最终回复），
给出按"预期收益 / 工作量 / 风险"排序的路线，以及每一步怎么验证。

## 先读
- `docs/M3-PROGRESS.md`（全部 M3 进展、剖析、教训）、`docs/research/FRAMEWORK-SPEEDS-2026-12-05.md`（各框架速度 + 与 Strata 同口径实测）、
  `docs/research/NVFP4-VS-Q4KXL-QUALITY.md`（量化质量结论）、`docs/attempts/*`（每次 Claude/Codex 双实现的对比与失败原因）、
  `docs/draft-train/P1-REPORT.md`（草稿头训练未过门）、`docs/proposals/opus.md`、`docs/PLAN.md`、`docs/MODEL-SEMANTICS.md`。
- 引擎源码 `engine/src/q4d/`：`decode.cpp`（T=1）、`decode_verify.cpp`（T 行验证）、`spec_loop.cpp`（GPU 常驻投机循环，WHILE/IF graph 节点）、
  `mtp.cpp`（MTP 草稿层）、`gemv.cu`（gemv2 + 专家 v2 kernel）、`kernels.cu`（HC/GDN/QSA/路由等）。

## 现状（RTX 5090，UD-Q4_K_XL，单路贪心，全部投机输出 == 贪心）
- 不投机 T=1：~237 tok/s（4.2 ms/token），每步 670 个 kernel，PDL 下 GPU 不空闲；带宽下限 1.74 ms（3.11 GB/token）。
- GPU 常驻投机循环（MTP 深度 1 + 96K 草稿词表）：同口径提示 代码 323.5 / 英文散文 294.0 / 中文 294.2 tok/s；深度 2：304 / 249 / 254。
- 验证成本：T=1 4.2 ms，T=2 5.9 ms，T=3 7.9 ms；MTP 草稿 ~0.2–0.3 ms/步。MTP 接受：d1 散文 ~0.70、代码 ~0.88–0.93；d2 条件接受 ~0.39–0.62。
- **对手（同一台机器、同口径实测）**：Strata 主线 v0.2.28（`--spec 5 --spec-min-p 0.5`）代码 456.2 / 英文 336.8 / 中文 336.0；
  加英文草稿词表 494.4 / 365.0 / 285.3。Basalt（NVFP4，自报）对话 454 / 散文 396 / 结构化 645，关草稿 305–313。

## 已知教训
- PDL 下 kernel 交接便宜；融合（路由进 gate/up、swiglu 进 down）两版都无收益：步时间 ≈ 各 kernel 自身串行工作延迟之和。
- 专家 GEMV（ncu）：long scoreboard + 计算依赖链，DRAM 27–33%；"只读不算"下限 15.1 µs/层，现 v2 kernel ~16 µs/层（路由专家）。
- NVFP4 在只量化权重时没有质量优势（同 4.5 bit 时 Q4_K 更好）；保留 UD-Q4_K_XL。
- Basalt 剖析：HC 降维/升维读是单路最大项（80 次 × 9–12 µs）；GDN 每层一个持久化 kernel 让关草稿 275 → 319 tok/s。
- DFlash2 草稿头微调 P1 未过门（+0.008 vs 门槛 +0.20）；MTP 多步微调是规划里的回退方案（2–4 GPU h）。P1 产出 64K 草稿子词表（中 99.29% / 英 99.11% 覆盖）。

## 你要回答的问题
1. 追上并超过 Strata（同口径 代码 ≥ 460、散文/中文 ≥ 340）最有效的路线是什么？量化每一步的预期收益（用上面的 ms 数据推算，例如"T=3 验证从 7.9 降到 X ms、
   自适应深度平均接受 Y → tok/s Z"），给出估算过程。
2. 验证多行的边际成本怎么降？（例如 HC / GDN / QSA / 专家在 T 行下的真正批处理、并集专家、宽窗口 kernel、持久化 kernel 等）
   哪些部分随 T 线性增长、哪些可以摊薄？
3. 自适应投机深度（按 MTP 草稿概率截断、最多 4–5 步）在本引擎的 GPU 常驻循环里怎么做？需要什么改动（T 的动态化、graph 条件节点）？
4. T=1 单步还有多少空间（HC 融合读、GDN 持久化 kernel、QSA、头部），值不值得做 megakernel？
5. 草稿侧：MTP 多步微调 vs 其他方案（例如更好的草稿词表、树形草稿）的性价比。
6. 给出 3–6 个月内的阶段划分（里程碑、验收标准），以及你认为应该放弃的方向。
