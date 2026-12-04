# Qwen4-35B-A3B 专用推理引擎

针对 Qwen4-35B-A3B（`qwen4exp` 架构，与 Qwen3.8-Flash-Next 同构）在单张 RTX 5090 上的单路解码做极限优化。

## 路线（混合）

- **正确性基准 + 预填充**：沿用 Strata（[PR #7774](https://github.com/Niko1221/Strata/pull/7774)，`q4_lite` 规格）与 llama.cpp 主线。
- **自研部分**：只重写 decode 路径——自定义权重布局、整步 decode megakernel、全程 GPU 内 MTP 循环。
- 详见 [docs/PLAN.md](docs/PLAN.md)；暂缓的改模型方案见 [docs/deferred-ideas.md](docs/deferred-ideas.md)。

## 基线（2026-12-04，单路 decode tok/s，RTX 5090）

本机实测（code / prose，详见 [bench/BASELINES.md](bench/BASELINES.md)）：

| 框架 | 量化 | 不开 MTP | 开 MTP |
|---|---|---|---|
| llama-server | UD-Q4_K_XL | 172.6 / 171.7 | 196.9 / 151.3 |
| Strata zb-stack | UD-Q4_K_XL | 252.9 / 238.5（含 lookup） | 346.6 / 270.2 |

目标：不开 MTP 400+，开 MTP 600+。带宽下限：每 token 读 3.11 GB 权重（GGUF 张量表实算）→ 100% 峰值约 575 tok/s（不开 MTP）。

## 目录

- `engine/` 自研引擎（C++/CUDA）
- `bench/` 基准脚本与结果
- `scripts/` 同步、远程执行、双实现辅助脚本
- `docs/` 计划、工作流、记录

## 机器

见 [docs/WORKFLOW.md](docs/WORKFLOW.md)。凭据不入库。
