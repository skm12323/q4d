# M3 进度（2026-12-05）：MTP 投机解码

## 已完成
- **A. MTP 草稿层**（blk.40，`engine/src/q4d/mtp.cpp`）：自研前向，接受率与 llama.cpp 相符（散文 d1 0.705 / 代码 0.875）。
- **B. T 行验证**（`decode_verify.cpp`）：`verify(tokens, T)` 一次跑 T 行，`commit(a)` 接受前 a+1 行。
  - GDN state / conv 历史 / PLE 历史每行写快照槽，commit 只拷回槽 a（无需回滚）。QSA/索引器 KV 按行偏移写 tail，未接受的行由下一轮覆盖。
  - 批处理：稠密投影 / 输出投影 / LM head 用 gemv2 按 T 列；HC（降维 split + up_mix）、combine、gate_inp、router 多行一次发射；
    GDN 递推多行 kernel（状态读一次，逐行推进并写快照）；MoE 用**专家并集**：所有行的 top-8 去重成 ≤32 槽，每槽一个 job 算全部列，
    down 用逐列路由权重，再按行逐位 gather 回 8 个槽。
  - 正确性来自 gemv2 列间批不变 + 多行 kernel 每步运算与单行相同 → 每行输出与 T=1 逐位一致。
  - 多行代码做成模板实例（`MR=true`），T=1 实例与之前完全相同（避免了一次 3% 的 T=1 回退）。
- **C. 主机驱动投机循环**（`tools/q4d_spec.cpp`）：草稿 D 步 → verify(D+1) → 接受 → commit → MTP 用真实 h 追赶。
  - **所有配置下投机输出 == 贪心输出（逐 token）。**

## 实测（5090，n_gen 256，参考 T=1 ≈ 213 tok/s）
| 深度 | 散文 tok/s | 代码 tok/s | 散文 tok/轮 | 代码 tok/轮 |
|---|---|---|---|---|
| 1 | 227.8 | 240.5 | 1.78 | 1.92 |
| 2 | 204.9 | **247.6** | 2.00 | 2.51 |
| 3 | 175.9 | 224.8 | 2.02 | 2.72 |

每轮耗时（d2）：草稿 1.07 ms、verify 7.9–8.3 ms、commit 0.4 ms、MTP 追赶 0.25–0.36 ms。
verify(T=2) 6.6 ms、T=3 7.9 ms，而 T=1 一步 4.7 ms —— verify 是瓶颈。

## verify(T=3) 剖析（批处理后，7.8 ms 跨度）
| 部分 | 时间 | 说明 |
|---|---|---|
| 专家 gemv2（gu + down，并集） | 2.84 ms | down（Q5_K 512→2048）只有 ~0.45 TB/s：短行每 warp 在途字节太少；T=1 也受影响 |
| 稠密 gemv2（T 列） | ~1.65 ms | 已接近带宽 |
| HC split + up_mix | 1.35 ms | 81 次 × 两个 kernel |
| GDN 递推 + out_norm | ~0.9 ms | |
| QSA 逐行（idx + attn） | ~0.7 ms | 行间有 KV 依赖，保持逐行 |

## 草稿头提速（2026-12-05 下午）
- MTP 的投影 / 专家 / eh_proj（4 路当 4 列）/ 头改用 int8 gemv2：全词表草稿 0.53 → 0.45 ms/步。
- **草稿子词表头**（`Mtp::set_subvocab`，工具里 `Q4D_SUBVOCAB=engine/data/sub96kz.i32`）：头只算打包的子词表行，argmax 后映射回 id。
  草稿只影响接受率，输出仍与贪心逐位一致。96K 版：草稿 0.45 → **0.30 ms/步**。
  - 子词表构成（`tools/build_subvocab_ext.py`）：P0 32K + 代码语料高频补到 40K + CJK token 按 id 补到 80K + 其余低 id 补到 96K。
  - 只用 P0 32K 时代码 E 2.73→2.47、中文 2.12→1.99（P0 子词表几乎不含代码，中文漏词 10.9%）；96K 版 E 损失约 1–2%。
- 端到端（n_gen 256，参考 ≈ 213；全部 SPEC == GREEDY）：

| | d1 散文 | d1 代码 | d1 中文 | d2 散文 | d2 代码 | d2 中文 | d3 代码 |
|---|---|---|---|---|---|---|---|
| 全词表头 | 232.8 | 241.9 | 214.2 | 189.9 | 247.2 | — | 210.5 |
| sub96kz | 229.0 | 247.8 | 219.6 | 196.0 | **253.9** | 197.7 | 224.5 |

（全词表中文的第一轮测量受干扰，偏低，重测 d1 为 214.2。）
- 结论：草稿已不是主要开销（d2 每轮 0.6 ms vs verify 6.7–8 ms）。剩余草稿成本是层本身（~0.2 ms/步，kernel 延迟）与每步主机同步。

## 专家 GEMV 提速（2026-12-05 晚，Claude + Codex 双实现，见 `docs/attempts/expert-gemv-comparison.md`）
- 采用 Claude 版：专家 K-quant 每 warp 逐行循环 4 行 + `__launch_bounds__(256, 8)`；逐位不变。每层 gate_up+down 27.0 → 22.8 µs。
- T=1 decode 213 → **226.6 tok/s**。投机（sub96kz，全部 SPEC == GREEDY）：

| | d1 散文 | d1 代码 | d1 中文 | d2 散文 | d2 代码 | d2 中文 | d3 代码 |
|---|---|---|---|---|---|---|---|
| tok/s | 264.8 | **282.8** | 250.9 | 223.7 | 270.0 | 213.6 | 243.1 |
| verify ms | 5.88 | 6.08 | 5.96 | 7.42 | 7.93 | 7.64 | 9.31 |

- 现在 d1 在三类提示上都最好；d2/d3 只对代码划算（散文/中文接受率低）。

## GPU 常驻投机循环（2026-12-05 夜，`engine/src/q4d/spec_loop.cpp`、`spec_kernels.cu`）
- token 全程在设备上：token 嵌入表（IQ4_NL 286 MB）整张进显存；PLE n-gram 表（11.5 GB）放 **CUDA pinned 主机内存**，GPU 经 PCIe 原地读
  （加载时 `per_layer_token_embd` 用 `ggml_backend_cuda_host_buffer_type()`，`load_mode = NONE`、`lazy_mode = OFF`）。设备端嵌入与 CPU 逐位一致。
- 接受判定、写历史 / 输出、按设备端 a 选快照提交（S / conv / PLE 历史）、选下一轮 h，全是 kernel；
  **整段生成是一个 CUDA graph WHILE 条件节点**（一次发射跑到 EOS），MTP 追赶第 i 步包在 IF(a ≥ i) 条件节点里。
- 踩坑：`cudaHostRegister` 锁 llama 的 mmap（PLE 默认按需 mmap 读）极慢；另拷一份 pinned 在 64 GB 上限下触发 cgroup OOM，连 ssh 会话一起被杀。
  现在测试都放在 `systemd-run --user --scope -p MemoryMax=56G` 里跑。
- 实测（sub96kz，n_gen 256，全部 GPU == GREEDY 且 SPEC == GREEDY）：

| tok/s | d1 散文 | d1 代码 | d1 中文 | d2 散文 | d2 代码 | d2 中文 | d3 代码 |
|---|---|---|---|---|---|---|---|
| 不投机 | 229.6 | 223.1 | 226.3 | | | | |
| 主机循环 | 258.8 | 274.5 | 244.5 | 223.5 | 272.4 | 218.5 | 245.4 |
| **GPU 循环** | **281.1** | **297.3** | **263.2** | 239.5 | 291.5 | 230.3 | 258.4 |

## gemv2 PDL（2026-12-05 夜）
- gemv2 与 q8_1 量化改用 PDL 发射：等上游之前先读静态 job 表、把稠密权重预取进 L2；mat_ids / 激活 / y 在 wait 之后读。输出逐字节不变。
- T=1 decode 226.6 → **234.2 tok/s**；GPU 循环 d1 代码 297.3 → **302.0**（GPU == GREEDY）。
- 剖析（T=1，670 个 kernel/步）：跨度 4.05 ms，GPU 空闲仅 11 µs；带宽下限约 1.95 ms，差距来自依赖链本身（每个 kernel 交接约 3 µs）。
  下一步的杠杆是**减少串行 kernel 数**：
  - 路由融进 gate/up GEMV（每块在 smem 重算 top-8，省 router kernel，每层约 5 µs）；
  - swiglu + q8_1 量化融进 down GEMV（每块自己算本专家 512 维输入，省 swiglu kernel，每层约 4–8 µs）；
  - GDN pre/recur/out_norm 合并；HC combine 与下一次 HC split 合并（需跨块同步，较难）。

## 专家 GEMV v2（2026-12-05 深夜，Claude + Codex astra medium，见 `docs/attempts/expert-gemv-v2-comparison.md`）
- ncu（sudo）定位：停在 long scoreboard + 计算依赖链，DRAM 只用 27–33%。
- 采用 Codex 版（TMA 双缓冲、qx 进 smem），逐位不变：路由专家每层 21.2 → 16.0 µs。默认开启。
- GPU 投机循环 d1：代码 **312.6**、散文 **296.5**、中文 **277.5** tok/s；T=1 decode ~233 tok/s。

## MoE 融合与专家格式覆盖（2026-12-05 深夜，见 `docs/attempts/moe-fusion-comparison.md`）
- 融合（路由进 gate/up、swiglu 进 down）：Claude 与 Codex 两版都逐位正确但**无收益**（kernel 数 670 → 630，跨度不变），默认关（`Q4D_FUSE=1`）。
- 专家 v2 kernel 扩到 Q5_K gate/up 与 Q6_K down（UD 混合量化，之前只覆盖一半层）：T=1 decode **~237 tok/s**；GPU 投机 d1 代码 **327–334**、散文 **309**、中文 **289**。
- 认识修正：PDL 下 kernel 交接便宜，步时间 ≈ 各 kernel 串行工作延迟之和；继续提速要缩短各 kernel 自身的延迟链（专家、HC、GDN、QSA），而不是减少 kernel 个数。

## 草稿头训练 P1（2026-12-05 启动）
- 交回 P0 的子 agent 续做：先落实 P0 报告的 5 项前置修正，再做累计 2M token 的生成、导出与两档学习率（5e-5 / 1e-4，mask）训练，按规划 §7 的门（50:50 中英 E +0.20，各语言 +0.10）判定；首个 2M 检查点收益 <0.05 即停下排查。
- 新增约束：重进程都放在 `systemd-run --user --scope -p MemoryMax=56G` 里；子词表按 E 损失 ≤0.03 在 32K/48K/64K/96K 间选（引擎侧证据：32K 对中文/代码覆盖不足）。
- 注意：训练对象是独立的 DFlash2 草稿模型，引擎目前用的是原装 MTP；DFlash2 进引擎是 M6 的工作（需 5 处 tap、5 层 GQA 草稿等），过离线门后再做。

## 下一步（按收益排序）
1. ~~专家 GEMV 效率~~（部分完成：27→22.8 µs/层；离带宽上限仍有 ~2×，序言延迟是主因，可试持久化 kernel / PDL）。原计划：gemv2 对 in=512 的 Q5_K down 与小 out 的专家 gu 每 warp 多行、提高在途字节；T=1 也会受益（down 15 µs → ~6 µs）。较难，按规则 Claude + Codex sol 双实现。
2. ~~MTP 提速~~（已完成：gemv2 + 96K 子词表头，0.55 → 0.30 ms/步）。余下：草稿 D 步在 GPU 上链式执行（需 GPU 端子词表嵌入），省每步主机同步。
3. ~~去掉主机往返~~（已完成：GPU 常驻循环）。原计划：commit 改指针轮换、草稿/验证/接受全在 GPU 上（graph 条件节点或设备端循环），省 commit 0.4 ms 与每轮同步。
4. gemv2 加 PDL + L2 预取（现为普通发射）。
5. 散文接受率低（d2 只 2.0 tok/轮）是 MTP 头本身的上限 → 训练草稿头（见 `docs/draft-train/P0-REPORT.md`）。
