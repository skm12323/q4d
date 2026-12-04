# 任务说明：Qwen4-35B-A3B 散文草稿头训练规划

写一份可直接执行的**训练规划**（不是代码，也不要真去训练）：让散文类文本在我们的自研 decode 引擎里，投机解码留 15% 余量后达到 600 tok/s 以上。中文输出，写到 `C:\Users\lenovo\Qwen\docs\proposals\draft-training-plan.md`，不要改其他文件、不要提交 git、不要连服务器执行命令。

## 必读材料（都在仓库里）
- `docs/draft-study/REPORT.md`：草稿调研全文（接受率实测、专家并集 U(T)、周期模型、各方案门槛、DFlash2 取特征位置的 bug 与补丁 `docs/draft-study/qwen4exp-tap.patch`、自训方案的粗估）。`docs/draft-study/cycle_model.py` 是周期模型。
- `docs/M0-RESULTS.md`、`docs/M1-PROGRESS.md`、`docs/MODEL-SEMANTICS.md`（模型结构）、`docs/proposals/opus.md` §5（引擎内 MTP / 草稿循环设计）、`docs/deferred-ideas.md`、`docs/WORKFLOW.md`（GPU 共用约定）。

## 约束与资源
- 硬件：一张云端 RTX 5090（32 GB，sm_120），14 vCPU，内存 cgroup 上限 64 GB，系统盘约 400 GB 可用，数据盘 50 GB（只放要保留的产物），出口带宽 100 Mbps（大文件走 ModelScope + aria2 约 11 MB/s）。
- 同一张卡同时在做引擎开发，训练必须安排成可中断、可续训的时段，说明如何分段（检查点间隔、每段时长）以及与 `flock ~/gpu.lock` 约定怎么配合。
- 目标模型权重：Unsloth GGUF（UD-Q4_K_XL / UD-IQ3_XXS）已在服务器上；官方 FP8（约 40 GB + 20 GB n-gram 表）与 BF16 safetensors 可下载但下载慢；DFlash2 草稿模型 `RadixArk/Qwen4-35B-A3B-Dflash2`（395M）已在 `~/models/draft/`。
- 训练时目标模型要提供隐状态特征（DFlash2 用第 19/23/27/31/35 层"HC 混合 + 归一化后、进注意力前"的张量）。考虑显存：目标模型 Q4 约 24 GB 显存，草稿训练能否与之同卡共存；还是先离线批量导出特征再训练（存储量要估算）。

## 规划需要回答
1. **选哪条路**：微调 DFlash2 / 多步训练内置 MTP 头 / 其他（如 EAGLE-3 式），给出理由和各自的预期散文 E（每轮产出）及按周期模型折算的 tok/s。
2. **数据**：自蒸馏数据怎么生成（提示来源、中英比例、散文/代码/agent 配比、开不开思考、温度、长度），需要多少 token，生成要多少 GPU 时间（目标模型生成速度可按 llama.cpp ~170 tok/s 单路、批量更高估算），存储量。
3. **特征获取**：在线（训练时跑目标模型）还是离线导出；导出用 llama.cpp（需要正确的取特征位置）还是 transformers；数据格式与大小。
4. **训练配方**：损失（KL / 交叉熵 / 多步 rollout）、序列长度、batch、学习率、步数、精度、优化器显存，单卡 5090 的时间估算。
5. **评估**：接受率与 E 的离线评估方法（与 docs/draft-study 的探针工具对接）、验证集、上线门槛（例如散文 E ≥ 某值才集成）。
6. **集成**：训练出的草稿如何进我们的引擎（权重格式、与 M3/M6 里程碑的衔接），以及在 llama.cpp 里先验证的路径。
7. **里程碑与工时**：分阶段、每阶段可检验的产出、GPU 小时与人工（AI agent）工时、和引擎开发的排期冲突怎么处理。
8. **风险与回退**。

数字要给推导依据；不确定的地方明说，并给出第一阶段用来消除不确定性的小实验。
