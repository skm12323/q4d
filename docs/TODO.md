# 待办与待修问题（2026-12-09）

每次有待办新增或完成，同步更新本文件和记忆（`qwen4-todo`）。

## 一、须修复的问题
1. **深验证在约 96K 以上的上下文显存不足**（夜间测试发现）：默认查找草稿 ≤ 12 时，`SpecLoop` 构造时 `cudaMalloc` 失败（深验证约多占 587 MiB）。xl_code_100k 与 ctl 三条 96K 都起不来；`Q4D_LOOKUP=0` 或 `Q4D_LOOKUP_D=3` 正常。
   - 修法候选：上下文很长时自动减少深验证槽数 / 上限；深验证缓冲按需分配；统计现有缓冲（GDN / PLE 快照 568 MiB 为主）看能否复用浅路径的。
2. **`Q4D_FUSE=1` 与 `Q4D_EXPERT_V3=0` 同时设置时深验证结果错误**（Codex 审查发现，默认配置不受影响）：深窗跳过独立 swiglu，但回退的 down kernel 不做融合 swiglu，读到未生成的 `u_qhe_`。修法：由最终选中的 down 实现决定是否跳过 swiglu。见 `docs/attempts/deepcost-review-astra.md` 第一节。
3. **底层入口不拒绝不支持的尺寸**：`launch_gemv2` 在 T 越界时静默不发射，深路由接受所有 T > 4 但只支持到 16 行。应显式报错（同上，第五节）。

## 二、待优化
### 深验证（`deepcost-gemini` 只有 Gemini 实现，Codex astra medium 已审查：`docs/attempts/deepcost-review-astra.md`）
不改算术、可与将来的 mma 叠加的项，按预期收益（T=13 每次验证）：
1. 路由时生成每个专家槽的命中行掩码，专家 kernel 直接读；减少空槽 CTA 调度；命中少的专家走轻量路径：300–750 µs
2. Q6_K LM head 深窗专用 kernel（不同 warp 处理不同 token 组、共享权重 tile）：250–650 µs
3. HC split 跨 token 复用解量化（一个 warp 处理几个 token）：150–350 µs
4. GDN 深窗预处理与输出归约去重：100–260 µs
5. 深路由尾部按行并行 top-8（与第 1 项共享）：70–180 µs
6. up_mix 尾组专门化、PLE 投影跨行共享、删无消费者写回：共约 65–280 µs
7. MTP 追赶只算前缀需要的 K/V 与索引（计入 catchup，不计入验证）
- 现状：T=13 验证 15.1 ms（T ≤ 8 每行 0.6–0.9 ms，T = 11–13 每行约 1.28 ms）；按实测成本回放，每行降到约 0.85 ms 时智能体改代码可到约 800 tok/s（现 748）。
- 执行建议：开发类交 Codex gpt-6.2-astra high（与 Gemini / Claude 子代理对比）。

### int8 mma（三方实现均未合入，分支 `attempt/deepmma-{claude,gemini,astra}`）
- 统一"每块精确整数 + 一次浮点缩放"后浅路径慢 6–15%；Codex 版深验证最快（T=13 12.9 ms，智能体改代码 840）但 KL 变差约 5 倍（待查原因）。
- 只有能把浅路径开销消掉时再考虑；Claude 子代理 v2（浅路径免 shuffle）最接近（原 24 条 −6%）。

### 其他
- 查找草稿策略：复述类收益较小（+17%）；可试按匹配质量动态调上限、查找后接 MTP 续写。
- 96K 时索引器选块改多块算法（约 2–3%）。
- Codex 审查附录：GDN 逐行快照 2 MiB/行/层（T=13 共 780 MiB 写入），若成首因再评估 checkpoint + 重放。

## 三、待测 / 待定
1. **Strata 对比**：新服务器需重搭（克隆源码、sm_120 编译、拆分 trunk GGUF、iq_pack、expert profile）；MTP 草稿需下载官方 MTP sidecar 并转换（**下载需用户确认**），服务端 Python 依赖也要装。
2. 旧草稿 `~/models/mtp-ft`：新服务器上已不存在（只重建了 mtp-ft2），本地备份里有 `M2_trainable.pt`，无需处理。
3. 夜间测试补测：修复显存问题后补跑主线默认在 96K / 100K 的长上下文与 ctl。

## 四、近期已完成（摘要）
- P3a：门控路由 v2、MTP 层 HC 两段、追赶合并（Codex）；P3b：专家只算命中行、T=2 专家流水线（Codex）。
- P4：编码智能体基准与回放工具；GPU 常驻后缀查找草稿（EMA 门控）；深验证 T ≤ 13（Codex）；深验证降本（Gemini）。智能体改代码 523 → 748（+43%），原 24 条不退化。
- 夜间矩阵测试完成（`bench/results/2026-12-09-overnight/`）。
