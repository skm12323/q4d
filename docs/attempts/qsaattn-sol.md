已在 `attempt/qsaattn-sol` worktree 实现 QSA 分段注意力，默认启用。设置 `Q4D_QSA_OLD=1` 可回退到旧内核。`git diff --check` 通过，静态检查覆盖了 0–2052 个 cell 的分段、合并和四行输出寻址。未连接服务器，CUDA 编译、逐位对拍和计时留待 RTX 5090 验证。

### 改动与设计

- **分段**。每个 256 线程块负责一行、一个 KV 头的一段，8 个查询头共用一次 FP16 K/V 读取。行内 cell 数 ≤128 时每段 8 个，≤512 时每段 16 个，其余每段 32 个。短行用小段缩短 V 累加链，2048 个 cell 时有 128 个有效块。每行固定发射 130 个分段块，空段在设备端提前退出。[kernels.cu](/C:/Users/lenovo/Qwen-attempts/qsaattn-sol/engine/src/q4d/kernels.cu:976)
- **合并**。分段块用 `q·k/16` 和 `expf` 写出 FP32 `(m, l, acc[256])`。合并块按全局最大分数重标定各段，计算 `acc / l`，再写可选 `opre`、经 `sigm(gate)` 门控的 `o` 和可选 q8_1 `qo`。[kernels.cu](/C:/Users/lenovo/Qwen-attempts/qsaattn-sol/engine/src/q4d/kernels.cu:1078)
- **逐位自洽与 CUDA Graph**。单行、验证和仅有 tail 的 MTP 都走同一对 kernel。行号只影响寻址，段边界和归约顺序由该行的 cell 数和列表顺序决定。工作区在 capture 前分配，Decoder 约 4.10 MiB，MTP 约 1.03 MiB。

### RTX 5090 时间预估

以下为关闭 PDL 时，主干 10 层 QSA 注意力的 split 与 merge 合计。

| 场景 | 旧版实测 | 新版预估 | 目标 |
|---|---:|---:|---:|
| 约 50 cell，T=1 | 190 µs | 90–170 µs | ≤190 µs |
| 2048 cell，T=1 | 2980 µs | 150–280 µs | ≤300 µs |
| 2048 cell，T=2 | 2480 µs | 230–430 µs | ≤450 µs |

### 验证命令

在仓库根目录运行。`P2K`、`P8K` 指向长提示文件，`P50` 指向约 50 token 的短提示文件。

```bash
export M=/path/to/model-shard1.gguf
P2K=/tmp/longp/2k.txt
P8K=/tmp/longp/8k.txt
P50=/path/to/short.txt
LOG=$(mktemp -d)
export Q4D_SUBVOCAB="$PWD/engine/data/sub64k_p1.i32"
unset Q4D_QSA_OLD Q4D_NO_PDL Q4D_NO_GPULOOP Q4D_NO_GRAPH

cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$HOME/src/llama.cpp"
cmake --build engine/build -j --target q4d_spec

bash bench/long_ctx.sh /tmp/longp | tee "$LOG/long.txt"
bash bench/m4_suite.sh engine/build/q4d_spec "1 2 3" | tee "$LOG/m4.txt"
test "$(grep -Fc '(GPU == GREEDY) (SPEC == GREEDY)' "$LOG/m4.txt")" -eq 9
```

用同一二进制对照新旧路径的 KL 和 nsys 分项。`q4d_spec` 的深度 `1` 会同时覆盖 T=1 贪心和 T=2 验证。

```bash
for old in 0 1; do
  for p in "$P2K" "$P8K"; do
    tag=$(basename "$p" .txt)
    flock "$HOME/gpu.lock" systemd-run --user --scope -q -p MemoryMax=56G \
      env Q4D_QSA_OLD="$old" Q4D_KL_SWEEP=128 \
      engine/build/q4d_spec "$M" 128 1 "@$p" | tee "$LOG/kl-$tag-$old.txt"
  done

  for p in "$P50" "$P2K" "$P8K"; do
    out="$LOG/qsa-$(basename "$p" .txt)-$old"
    flock "$HOME/gpu.lock" systemd-run --user --scope -q -p MemoryMax=56G \
      env Q4D_QSA_OLD="$old" Q4D_NO_PDL=1 Q4D_NO_GPULOOP=1 \
      nsys profile -t cuda --cuda-graph-trace=node --export=sqlite -o "$out" \
      engine/build/q4d_spec "$M" 64 1 "@$p"
    python3 tools/nsys_graph_breakdown.py "$out.sqlite"
    nsys stats --report cuda_gpu_kern_sum "$out.nsys-rep" | grep 'k_qsa_attn'
  done
done
```