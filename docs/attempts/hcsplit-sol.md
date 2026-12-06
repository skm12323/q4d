已在 `attempt/hcsplit-sol` 完成 HC split 访存重排和微基准。`git diff --check`、权重搬运覆盖、lane 索引顺序和输出位置的静态检查通过。CUDA 编译、逐位对拍和计时待 RTX 5090 验证。

### 改动与设计

- **T=1** 使用独立模板，每个 CTA 处理同一路的 4 个输出行。每个 warp 用 16 B `cp.async` 把一路的 2,176 字节 Q8_0 权重搬进共享内存，在 warp 内同步后计算。
- **T=2–4** 每个 CTA 处理 2 个输出行。各 token 行由独立 warp 并行计算，共用 CTA 内的权重。更多 token 行沿 `blockIdx.z` 使用同一搬运方式，权重地址或行距未满足 16 B 对齐时回退到旧 kernel。新版 split 默认启用，接管原 `Q4D_HC_ROWS` 的降维实验分支。[gemv.cu](/C:/Users/lenovo/Qwen-attempts/hcsplit-sol/engine/src/q4d/gemv.cu:146)
- 每个 lane 保留偶数块和奇数块两条独立的累加链，沿用原 `warp_sum`，最后按 `part0 + part1` 写 `P`。权重搬运在 `pdl_sync()` 前发起，激活读取在其后。`k_hc_up_mix` 未改动。
- 微基准用 80 组 260 行和 1 组 256 行的随机 Q8_0 权重，每张图连续发射 81 次。分别报告 `T=1–4` 新旧 kernel 的平均 µs/次，对全部输出执行 `memcmp`，失败时返回非零退出码。[hc_split_bench.cpp](/C:/Users/lenovo/Qwen-attempts/hcsplit-sol/engine/tools/hc_split_bench.cpp)

### 5090 时间预估

| T | 预估 µs/次 | 验收目标 |
|---|---:|---:|
| 1 | 2.3–2.9 | ≤ 2.5 |
| 2 | 2.7–3.4 | |
| 3 | 3.0–3.9 | ≤ 3.5 |
| 4 | 3.6–4.5 | |

按 81 次计，`nsys` 的 HC split 目标合计是 **T=1 ≤ 203 µs、T=3 ≤ 284 µs**。

### 验证命令

在新 worktree 的仓库根目录运行。`BASE` 指向同一工具链编译的 `a6b91e9` 基线构建目录。

```bash
BASE=/path/to/a6b91e9/build
MODEL=/path/to/shard1.gguf
B="$PWD/engine/build-hc-split"
LOG=$(mktemp -d)
PROMPT='Write a calm paragraph about a harbour town at dusk.'

cmake -S engine -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$HOME/src/llama.cpp"
cmake --build "$B" -j --target hc_split_bench q4d_bench q4d_spec

unset Q4D_NO_PDL Q4D_NO_GRAPH Q4D_NO_GPULOOP Q4D_HC_ROWS
export Q4D_SUBVOCAB="$PWD/engine/data/sub64k_p1.i32"

flock "$HOME/gpu.lock" "$B/hc_split_bench"
flock "$HOME/gpu.lock" env Q4D_NO_PDL=1 "$B/hc_split_bench"

flock "$HOME/gpu.lock" "$BASE/q4d_bench" "$MODEL" 256 "$PROMPT" >"$LOG/base.txt"
flock "$HOME/gpu.lock" "$B/q4d_bench" "$MODEL" 256 "$PROMPT" >"$LOG/new.txt"
cmp <(head -n -2 "$LOG/base.txt") <(head -n -2 "$LOG/new.txt")

M="$MODEL" bash bench/m4_suite.sh "$B/q4d_spec" "1 2 3" | tee "$LOG/m4.txt"
test "$(grep -Fc '(GPU == GREEDY) (SPEC == GREEDY)' "$LOG/m4.txt")" -eq 9

flock "$HOME/gpu.lock" env Q4D_NO_PDL=1 nsys profile \
  -t cuda --cuda-graph-trace=node --export=sqlite -o "$LOG/hc-split" \
  "$B/q4d_spec" "$MODEL" 64 2 "$PROMPT"
python3 tools/nsys_graph_breakdown.py "$LOG/hc-split.sqlite"
```