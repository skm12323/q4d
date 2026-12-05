# 基线（2026-12-04，RTX 5090 32GB，Xeon Gold 6530 14 vCPU，内存 cgroup 上限 64GB）

单路 decode，贪心，关闭思考，256 个新 token，5 次取中位数（`bench/server_decode.py`），机器空闲时顺序测（`bench/run_baselines.sh`）。

## 单路 decode tok/s（code / prose）

| 框架 | 模式 | UD-Q4_K_XL | UD-IQ3_XXS |
|---|---|---|---|
| llama.cpp `llama-bench` tg128 | 不开 MTP（纯 GPU 循环） | 206.9 | 206.8 |
| llama-server | 不开 MTP | 172.6 / 171.7 | 171.2 / 172.7 |
| llama-server | MTP 深度 1 | 182.9 / 159.0 | 191.6 / 163.5 |
| llama-server | MTP 深度 2 | 196.9 / 151.3 | 204.5 / 155.2 |
| Strata（zb-stack） | "raw"（`--spec 4` 后缀查表） | 252.9 / 238.5 | 279.8 / 255.2 |
| Strata（zb-stack） | MTP `--spec 4` | **346.6 / 270.2** | **351.9 / 271.7** |

## 预填充 tok/s

| 框架 | 4K | 16K |
|---|---|---|
| llama.cpp `llama-bench` pp4096 | 10,029（Q4）/ 8,359（IQ3） | — |
| Strata raw（Q4） | 7,608 | 8,721 |
| Strata raw（IQ3） | 5,816 | 8,807 |

## Strata 自带 suite（`strata_bench.py --runs 3`，Q4_K_XL）

| | chat decode | agent decode |
|---|---|---|
| raw | 242.2 | 233.0 |
| MTP | 288.6 | 290.3 |
| #7785 报告（9950X3D） | 232.9 / 293.2 | 222.6 / 294.1 |

→ 复现成功：Xeon 6530 上与 9950X3D 的社区数据基本一致。

## 结论

1. **llama.cpp 不受带宽限制**：Q4_K_XL（每 token 读得更多）与 IQ3_XXS 的 tg128 完全一样（207），说明瓶颈是每步固定开销（kernel 数量/启动/同步），不是权重读取。这正是自研 decode 路径要打的点。
2. **服务端开销显著**：llama-bench 207 → llama-server 172，约 17% 花在采样、HTTP、调度。
3. **llama.cpp 的 MTP 收益小**：code +14%，prose 反而 −12%（深度 2 接受率约 0.39）。Strata 的 MTP 在 code 上 +37%、prose +13%。
4. **当前要超越的参考**：Strata MTP 347 / 270（Q4_K_XL）。不投机的纯解码对标数字还需单独测（Strata 关闭投机）。
5. Q4_K_XL 与 IQ3_XXS 在 Strata 上差距也小（253 vs 280 raw），同样主要受开销限制。


## 2026-12-05 更新：Strata 最新主线 vs 本项目（同提示 code / prose / zh，256 token）
| 配置 | code | prose | zh |
|---|---|---|---|
| Strata v0.2.28 `--spec 5 --spec-min-p 0.5 --pcie-frac 0` | 456.2 | 336.8 | 336.0 |
| 同上 + 英文草稿词表 + HC_Q8 + SPEC_COST | 494.4 | 365.0 | 285.3 |
| 本项目 GPU 循环 MTP d1 + sub96kz | 323.5 | 294.0 | 294.2 |
| 本项目不投机 | ~245 | ~246 | ~247 |
详见 `docs/research/FRAMEWORK-SPEEDS-2026-12-05.md` §5。
