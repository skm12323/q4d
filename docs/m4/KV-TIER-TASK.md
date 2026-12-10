# 任务：KV 分层 —— 主机内存中的 base KV + GPU 热区缓存（1M 方案第 ③ 步，解码 / 验证侧）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 背景
- 引擎：Qwen4-35B-A3B 单路解码。10 个 QSA 层（3,7,…,39）有 KV：每 cell K、V 各 512 个 f16（2 个 KV 头 × 256），即每 cell 每层 2 KiB。llama.cpp 预填充后，`Decoder::attach`（`engine/src/q4d/decode.cpp:182`）直接拿 llama 的缓存指针作 base：`kv_k_[il]` / `kv_v_[il]`（cell `[0, n_base)`），新 token 写进引擎自己的 tail（`tail_k_` / `tail_v_`，GPU）。
- 现在可以让 llama 把注意力 KV 放进 pinned 主机内存（环境变量 `LLAMA_KV_HOST=1 GGML_CUDA_HOST_ZERO_COPY=1`，补丁见 `engine/patches/llama-kv-host.patch`；索引器缓存 `idx_base_` 仍在 GPU）。这时 `kv_k_` / `kv_v_` 是主机指针，引擎 kernel 经 UVA 直接跨 PCIe 读。实测 96K 时解码从 420.6 掉到约 238 tok/s：每步每层要零散读约 2048 个 cell（4 MiB），10 层约 40 MiB。
- 每层每步选中的 cell 由索引器给出：`idx_select` 输出 `cells[]`（被选池按编号升序，每池 4 个连续 cell，然后是尾部 `p, p-1, …`）与 `n_cells`；`qsa_attn(qn, kb, vb, n_base, kt, vt, cells, n_cells, …)`（`kernels.cu`，默认 `k_qsa_part` + `k_qsa_combine`）按 `cc < n_base ? kb + cc*512 : kt + (cc-n_base)*512` 取每个 cell 的行（K、V 同理，再加 `kv*HEAD_DIM`）。T=1 调用在 `decode.cpp:315-331`，深验证（T 行，T≤13，行距 `IDX_CELL_STRIDE` / `IDX_COUNT_STRIDE`）在 `decode_verify.cpp:244` 起。
- 12-10 用真实选块转储做过缓存模拟（`tools/sel_analyze.py`，结果 `bench/results/2026-12-10-longctx-step0/sel_analyze.txt`）：相邻步选中池重合 60–73%；每层"最近 16K token 窗口 + 4096 池 LRU"时未命中 3–5%，每步约 1.2–2.0 MiB；1024 池时 5–18%。PCIe 实测约 50–56 GB/s（随机 8 KiB 块约 50 GB/s，每次发射约 5 µs 固定开销）。

## 要做的
在 GPU 上为每个 QSA 层维护 base KV 的热区缓存，使 base 在主机内存时解码 / 验证速度接近 base 在显存时（96K 目标 ≥ 400 tok/s，现 238；在显存时 420.6）。建议（可改）：
- 每层缓存 S 个池槽（每槽 4 cell，K、V 各 4 KiB），默认 S=8192（32K cell，每层 64 MiB，10 层 640 MiB），可用环境变量调；`map[pool] → slot`、`slot → pool`、每槽"最近使用的步号"，都在设备上。
- 每次前向（T=1 或验证 T 行）在 `idx_select` 之后、`qsa_attn` 之前：
  1. 计划 kernel：扫所有行的 cell，`c < n_base` 的按池查表；命中则盖本步戳，未命中去重后分配槽（只能淘汰本步没用到的槽，例如时钟算法），更新映射，列出拷贝任务；然后把 cell 列表改写成缓存里的位置 `slot*4 + (c&3)`（`c >= n_base` 的 tail cell 不变）。
  2. 拷贝 kernel：多 CTA 把未命中池的 K/V 从主机 base 拷进缓存槽。
  3. `qsa_attn` 的 `kb`/`vb` 改为缓存基址（`n_base` 不变；因此要求 `S*4 ≤ n_base`，否则不启用缓存）。
- attach 时预热：把 base 最后 S 个池整块拷进缓存（与"最近窗口"等价的起点）。
- 只在 base 确实在主机内存时启用（例如 `cudaPointerGetAttributes`），base 在显存时完全走原路径；开关 `Q4D_KV_CACHE_POOLS`（0 = 关）。
- 输出统计：每步平均未命中池数（调试开关即可）。

## 约束
- **逐位一致**：缓存只是同一份 f16 数据的拷贝，cell 顺序不变，所以注意力结果必须与 base 直接读完全相同；`Q4D_VERIFY_CHECK=1`（T=1..13 logits / 隐藏状态 / 所有前缀提交逐位对拍）必须通过，GPU 循环输出 GPU == GREEDY。
- 可被 CUDA graph 捕获（每步的步号、时钟指针等都在设备上，不新增 host 同步）；PDL 照现有写法（kernel 开头 `pdl_sync()`）。T=1 graph 与各 T 的验证 graph 都要正确。
- `Q4D_DUMP_SEL` 的选块转储须仍是改写前的原始 cell（它在 `decode.cpp` 里，转储要放在改写之前）。
- base 在显存时（默认配置）不能有任何变化或变慢。
- 说明显存占用、每步额外 kernel 与预期耗时（命中 / 未命中各多少 µs），以及深验证 T=13 时 13 行并集的处理。

## 验证（我来跑）
- `LLAMA_KV_HOST=1 GGML_CUDA_HOST_ZERO_COPY=1 Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/ctlp/ctl_code_32k.txt`（以及 96K）
- `LLAMA_KV_HOST=1 GGML_CUDA_HOST_ZERO_COPY=1 Q4D_UBATCH=2048 engine/build/q4d_spec $M 256 5 @/tmp/ctlp/ctl_code_96k.txt`：GPU 循环 tok/s 与 GPU == GREEDY，未命中统计
- 默认配置（KV 在显存）的 `Q4D_VERIFY_CHECK` 与 `bench/ctl_len.sh` 不变
