# 任务：长上下文 QSA 预填充的显存与吞吐（llama.cpp 侧，1M 方案第 ③ 步预填充部分）

只写代码，不要连服务器。llama.cpp 源码不在本仓库，相关文件的副本在 `docs/m4/llama-src/`（来自服务器 `~/src/llama.cpp` 的 `q4d-kv-host` 分支：`qwen4exp.cpp`、`models.h`、`llama-graph.cpp/.h`、`ggml.h`、`llama-memory-hybrid-idx.cpp/.h`）。请在副本上修改，并在回复里给出**相对 llama.cpp 根目录的 unified diff**（我在服务器上 `git apply`），同时列出设计、预期收益、我要跑的命令。

## 背景
- 模型 Qwen4-35B-A3B（llama.cpp 架构名 qwen4exp），40 层中 10 层 QSA（稀疏注意力）：索引器给每 4 个 cell 一个池化键打分（`ggml_lightning_indexer`，输出 `score [n_pool, n_tokens]` F32），每个 token 取前 512 个池（`ggml_top_k`），再加未凑满的尾部，得到 `n_sel = 2051` 个 cell；`ggml_top_k_mask`（默认的融合路径 `cparams.fused_top_k_mask`）生成稠密掩码 `sel [n_kv, n_tokens]` F16，交给 FA（`build_attn_mha`）。CUDA FA 内部再把稠密掩码压缩成索引（按查询分组的并集），只读选中的 K/V。见 `qwen4exp.cpp` 的 `build_qsa_sel`（约 825 行起）、`build_attn_qsa`（约 963 行起）、`build_inp_kpool`（`pool_mask` 输入 `[n_pool, n_tokens]` F16）。
- 1M 方案：注意力 KV 放 pinned 主机内存（环境变量 `LLAMA_KV_HOST=1`，见 `llama-kv-cache` 补丁；`=2` 时索引器缓存也放主机），引擎解码时经 GPU 热区缓存读取（已完成）。预填充仍由 llama.cpp 做。
- 实测（RTX 5090 32 GB，权重约 23 GB 在显存）：
  - KV 在显存时预填充 96K 深度约 7.8K tok/s，几乎不随深度下降。
  - KV 在主机、不开零拷贝时，调度器每个 ubatch 把每层整份 K/V 视图拷到 GPU（n_kv × 1 KiB × 2 / 层），所以 ubatch 越大越好；但 `sel [n_kv, n_tokens]`、`score [n_pool, n_tokens]`、`pool_mask` 都随 n_kv × n_tokens 增长，1M 深度时 ubatch 2048 的计算缓冲就要 10 GB 以上而爆显存（ubatch 512/1024 能跑，约 0.4–1.1K tok/s）。
  - 开零拷贝（kernel 直接跨 PCIe 读 K/V）时 1M 约 1.0K tok/s、96K 只有约 1.3K tok/s（FA 按查询组零散读 512 B 行）。
- 我的思路（正在实现，供参考，你可以另辟方案）：环境变量 `QWEN4_QSA_QCHUNK=c` 时，`build_qsa_sel` 在写完索引器缓存后按每 c 个查询一块分别做 score / top_k / top_k_mask，`build_attn_qsa` 写完 K/V 后对每块各做一次 FA 再 concat，使大张量只按块存在、可被图分配器复用。

## 要做的
让 KV 在主机内存时，1M 深度的预填充能用更大的 ubatch（≥ 4096）且不爆显存，吞吐尽量高（目标 1M 深度 ≥ 3K tok/s，256K ≥ 5K tok/s）；KV 在显存的默认路径不能变慢、数值不变（开关关闭时完全不变）。可考虑：
- 查询分块（如上）；
- 进一步减少每 ubatch 的 PCIe 量：例如只把本 ubatch 选中并集的 K/V 收集成紧凑缓冲（`ggml_get_rows` 从主机读、紧凑掩码），代替整份拷贝；或其他你认为更好的办法；
- `pool_mask` 输入本身 `[n_pool, n_tokens]` F16 在 1M、ubatch 4096 时约 2 GB，看能否改为在 GPU 上生成或分块。
说明每种方案的显存公式、每 ubatch 的 PCIe 字节数和预期吞吐，再决定实现哪个。

## 约束
- 只改 llama.cpp 侧（模型图 / 输入构建；如需新 ggml 算子请尽量避免，确需则给出 CUDA 实现）。
- 开关默认关闭；关闭时图与数值完全不变。打开时每个 token 的选块集合必须与不分块时相同（打分与 top-k 按列独立），注意力数值允许因 FA 分组不同而有极小差别，但要说明。
- 不新增 host 同步。

## 验证（我来跑）
- `llama-bench -m $M -ngl 99 -p 4096 -n 0 -ub {2048,4096} -d {262144,1040384}`，环境 `LLAMA_KV_HOST={1,2}` + 你的开关
- KV 在显存、32K 深度时开关开 / 关的速度
- 引擎 `q4d_spec` 在 96K 提示上 `LLAMA_KV_HOST=1 Q4D_UBATCH=4096` + 开关的预填充时间与 GPU == GREEDY
