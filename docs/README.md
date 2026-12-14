# 文档索引

> 说明：`m4/`、`attempts/`、`proposals/`、`research/`、`draft-study/` 里的大部分文档是开发过程中由 AI 助手（Claude、Codex、Gemini）起草的任务说明、实现总结和方案原文，按当时的状态原样保留，可能含有过时的数字、路径和结论；以 `TODO.md` 和根目录 README 为准。文中出现的本地路径（如 `C:\Users\...`、`~/...`）是开发机上的位置，不是仓库内文件。

## 当前（先看这些）
| 文档 | 内容 |
|---|---|
| [TODO.md](TODO.md) | 待办、建议顺序、每项优化的实测记录（"四、近期已完成"按日期倒序），以及 12-12 的待办复核 |
| [WORKFLOW.md](WORKFLOW.md) | 机器、同步、GPU 约定、双实现流程、备份与 checkpoint |
| [M4-LONGCTX.md](M4-LONGCTX.md) | 长上下文（256K–1M）方案与测量 |
| [MODEL-SEMANTICS.md](MODEL-SEMANTICS.md) | Qwen4-35B-A3B 各算子的语义与数值约定（实现时对照） |
| [../bench/BASELINES.md](../bench/BASELINES.md) | 各时期基线与对比数字 |

## 任务说明与双实现记录
- `m4/*-TASK.md`：交给 Codex（以及 Claude Duet）的任务说明，每份写了背景、实测、目标、逐位约束与验证命令。按主题：
  - 专家：`EXPERT-*`；
  - 稠密 / 路由：`DENSE-DEEP`；
  - HC：`HC-*`、`UPMIX`；
  - GDN：`GDN-*`；
  - QSA / 索引器：`QSA-ATTN`、`IDX-*`、`KV-TIER`；
  - 预填充：`PREFILL-QCHUNK`；
  - 深验证：`DEEP-*`；
  - MTP：`MTP-MULTIROW`；
  - 树形验证：`TREE-VERIFY`（12-12 阶段 0 停止）。
- `m4/llama-src/`：交给 Codex 参考的 llama.cpp 源码片段。
- `attempts/`：各次 Codex / Gemini / 子代理实现的总结（与 git 分支 `attempt/*` 对应），以及审查记录。
- `proposals/`：路线与提速方案的多方提案（Claude / Codex / Gemini）原文。

## 草稿模型
- [N2a 模型卡](release/mtp-n2a/README.md) 列出了适用分片、安装命令、校验值及性能对比。可直接[下载 N2a 权重](https://github.com/skm12323/q4d/releases/download/mtp-n2a-v1/qwen4-35b-a3b-mtp-n2a.gguf)或查看 [mtp-n2a-v1 发布说明](https://github.com/skm12323/q4d/releases/tag/mtp-n2a-v1)。基准脚本默认从 `~/models/mtp-n2a` 加载打好补丁的模型。
- [draft-train/](draft-train/) 记录 MTP 草稿层微调（R2A 配方、N1 / N2 两轮、脚本与工具 `tools/mtp_weights.py`、`mtp_requant.py`）。
- `draft-study/`：早期草稿方案研究（DFlash2 等）。

## 历史阶段文档（只作记录，内容已过时）
`PLAN.md`（最初计划）、`M0-RESULTS.md`、`M1-PROGRESS.md`、`M2-PROGRESS.md`、`M3-PROGRESS.md`、`m2/`、`m3/`、`M4-PROGRESS.md`、`M4-STATUS-2026-12-06.md`、`M4-HEADROOM.md`、`ROADMAP-M4.md`（12-06 路线，目标已全部超过）、`PROFILE-2026-12-04.md`、`deferred-ideas.md`。

## 参考与研究
- `ref/`：llama.cpp 与 Strata 的相关说明摘录。
- `research/`：框架速度对比（12-05）、NVFP4 与 Q4_K_XL 质量对比（结论：保留 UD-Q4_K_XL）。
