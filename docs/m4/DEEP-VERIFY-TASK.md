# 任务：验证行数扩到 T = 13，供查找草稿使用（P4）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期、我要跑的命令。

## 背景
- GPU 常驻投机循环（`engine/src/q4d/spec_loop.cpp` 的 `capture()`）现在最多验证 T = 4 行：`common.hpp` 的 `RECUR_SLOTS = 5`，`Decoder::VMAX = RECUR_SLOTS - 1`，草稿深度 D ≤ 3。
- 刚加入了**后缀查找草稿**（`spec_kernels.cu` 的 `k_lookup_scan` / `k_lookup_decide`，`LookupState`）：在编码智能体场景下，查找草稿命中时接受率接近 100%。离线回放（`tools/lookup_replay.py`，`docs/M4-PROGRESS.md` 的 P4 阶段 0）显示：查找草稿上限从 3 提到 8–12 时，智能体基准从约 +18% 提到 +50% 以上。所以需要更深的验证。
- 目前 MTP 自适应深度 ≤ 3 是最优的（每多验证一行约 0.81 ms，MTP 深层草稿不划算），这一点不变；只有查找草稿走深验证。

## 要做的
1. **验证支持 T 最多 13 行**（查找草稿最多 12 个）。
   - 引入单独的最大验证行数（如 `VMAX_DEEP = 13`）和查找草稿上限 `DL`（默认 12，可用环境变量改，如 `Q4D_LOOKUP_D`）；MTP 自适应深度 `D_` 保持 ≤ 3。
   - 需要检查和扩展的地方（不限于）：
     - `RECUR_SLOTS`（GDN 状态环形缓冲、PLE 历史槽、`k_advance`、`spec_accept` 的槽位推进）；
     - 验证用的各类多行算子：`gemv2`（模板只到 T = 8，T > 8 可以分两批，每行结果不变）、专家 kernel（v3 模板 T ≤ 4、通用 ≤ 6、并集表 `UMAX = 8T`、`make_expert_gemv_plan` 的任务数上限）、`gate_router` v2（`sid[6]`、`swn[48]`、尾部每行一个 warp 要求 NT/32 ≥ T）、HC（`hc_up_mix` 多行、`gemv_hc_split` 的 T 分支）、GDN 融合多行、QSA 多行（`qsa_prep/qsa_attn/idx_*` 的行数上限）、PLE 行、`HcRows` 等；
     - `decode_verify.cpp` 的按 T 的并集表 `bvt_gu_[t]` / `bvt_down_[t]`、各缓冲区尺寸；
     - `spec_loop.cpp`：T = 2..13 的验证 IF 子图（`Conds h[8]` 只有 8 个，要扩）、`build_vtok`、`spec_accept`（D 变成运行时的有效深度）、`set_merge_conds`（合并的 MTP 前向 R = a+1 行）。
   - **MTP 合并追赶**：`Mtp` 的多行前向现在最多 4 行。查找草稿一次接受很多个时，可以扩到 13 行；也可以只追赶最后若干个位置（MTP 只影响接受率，不影响正确性）。请选你认为合适的方案并说明。
2. **T ≤ 4 不能变慢**。之前把 `RECUR_SLOTS` 改成 7 时，T = 4 的验证慢了约 150 µs、原因没查明（见 `docs/M4-PROGRESS.md` 的"下一阶段第 1–3 项"一节）。请先从代码上分析可能原因（缓冲区布局、槽位取模、按 T 的表大小、任务数上限导致专家走了通用路径等），在设计上避免；如果需要，深验证可以用单独的缓冲区 / 槽数，而浅验证路径保持原样。
3. 查找草稿接入：`k_lookup_decide` 的上限从 D 改为 DL，`set_verify_conds` 选择 T = L + 1 的子图。

## 约束
- **逐位一致**：所有 T 下，验证第 r 行与 T=1 路径逐位相同（现有不变量）；GPU == GREEDY、SPEC == GREEDY。
- 可被 CUDA graph 捕获；PDL 照现有写法。
- 编译时间和显存要可接受（说明新增了多少模板实例、多占多少显存）。
- `Q4D_LOOKUP=0` 或 `Q4D_LOOKUP_D=3` 时行为与现在完全相同。

## 验证（我来跑）
- `bench/m4_suite.sh engine/build/q4d_spec A`（原有路径不变、不变慢）
- `bench/agent24.sh /tmp/agentp /tmp/agent_out 1024`（编码智能体基准）、`bench/adapt24.sh`（原 24 条）
- 每多验证一行的耗时：用 `Q4D_SPEC_LOG` 的 verify_us 按 T 统计，或 `bench/nsys_verify.sh`
