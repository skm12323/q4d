# 计划

> 历史文档（只作记录，数字与计划已过时）；当前状态见仓库根目录 README.md 与 docs/TODO.md。

## 阶段 0：环境与基线（约 2–3 天）
- 服务器初始化：内存用 cgroup 卡到 64GB（见 WORKFLOW.md）、驱动/CUDA 13.x、编译工具链、Nsight Systems/Compute、数据盘挂载与备份。
- 下载 Unsloth `Qwen4-35B-A3B-GGUF`（UD-Q4_K_XL、UD-IQ3_XXS）与官方 FP8 权重（作数值参考）。
- 编译 llama.cpp 主线（≥ #33626）与 Strata #7774 分支（`-DSTRATA_GEOMETRY=q4_lite`，sm_120）。
- 复现基线：llama-bench tg128/pp4096，strata_bench.py；记录到 `bench/results/`。
- Nsight Systems 剖析两者单步 decode：kernel 数、启动间隙、各段耗时、带宽利用率。

## 阶段 1：参考实现与数值对齐（约 2 周）
- 只做 decode 的最小引擎骨架：加载（复用 Strata 的 iq_pack / 切分工具或直接读合并 GGUF）、逐算子朴素 kernel。
- 逐层与 llama.cpp / Strata 对齐隐状态与 logits（top-1 一致率、KL）。
- 预填充先调用 Strata 路径生成 KV / GDN 状态。

## 阶段 2：自定义权重布局 + 算子融合（约 2 周）
- 离线重排：专家按访存顺序连续存放、路由与共享专家合并读取；评估 sm_120 原生 FP4/FP8。
- 融合 4 路残差门控 + RMSNorm + 路由 GEMM；GDN 递归与投影融合；MoE grouped GEMV。
- 目标：不开 MTP ≥ 300 tok/s。

## 阶段 3：megakernel + GPU 内 MTP（约 3–6 周，最不确定）
- 整步 decode 常驻 kernel，层间 GPU 内同步。
- MTP 草稿/验证/拒绝采样/状态回滚全部在 GPU 内完成。
- 目标：不开 MTP 400+，开 MTP 600+。

## 之后
- 服务层（OpenAI 兼容）、4090（sm_89）移植、长上下文验证。

## 难点任务的双实现
见 [WORKFLOW.md](WORKFLOW.md)。
