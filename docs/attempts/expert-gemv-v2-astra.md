已在 worktree `attempt/expert-gemv-v2-astra` 实现专家 GEMV v2，并接入 decode、verify 和 MTP。设置 **`Q4D_EXPERT_GEMV=1`** 即可启用，默认仍走旧版。按要求只做了源码检查，`git diff --check` 通过。编译、逐位一致性和 ≤14 µs 的性能目标都待 RTX 5090 验证。

### 内核设计

每个 CTA 有 8 个 warp，负责同一 job 的一段连续行。线程 0 用 `cp.async.bulk` 把整块权重搬入双缓冲 smem，8 个 warp 都参与计算。首个阶段同时搬入该 CTA 所需的全部 `qx`，此后跨 tile 复用。两个权重槽各用一个 `mbarrier`，计算当前 tile 时，下一 tile 的搬运可以在途。

| 权重 | 每 tile 行数 | 权重搬运量 | 行内映射 |
|---|---:|---:|---|
| gate/up Q4_K | 8 | 9,216 B | 1 warp/行 |
| down Q5_K | 16 | 5,632 B | 1 warp/行，每 warp 顺序算两行 |
| 共享 gate/up Q8_0 | 4 | 8,704 B | 2 warp/行，经 smem 合并 |
| 共享 down Q8_0 | 8 | 4,352 B | 1 warp/行 |

- **smem** 每 CTA 的动态分配为 gate/up `18,432 + 2,560 × T` B，down `11,264 + 640 × T` B，另有 `16 + 32 × T` B 静态 barrier 和归约存储。
- **逐位一致性** 按旧版保留了 lane 分工、超块累加顺序、FP32 运算、warp shuffle 顺序和逐列路由缩放。K-quant 改为成对解包整数 scale/min。共享 Q8_0 的双 warp 加法和单行 F32 门控也保留原顺序。预期与旧版逐位相同，bench 会同时对照独立单列结果和旧内核结果。
- **接入与回退** `make_expert_gemv_plan` 在建批时检查静态 job 表，按 SM 数分配每个 job 的 CTA 数，无需额外设备表。发射使用 `q4d_launch`。动态路由、激活和输出都在 PDL wait 后访问，负槽在搬运前退出。形状、基址或步长对齐不符，以及 `T > 4`，均整批回退。原 `gemv2`、`gemv2_batch`、`gemv2_blocks` 接口保留。

### 性能口径与风险

原 `stream` 每层只读约 **15.20 MB** routed 权重；新增的 `stream_full` 加上共享专家和单行门控，每层约 **18.55 MB**。按 1.6 TB/s 估算，权重传输下限分别约为 **9.5 µs** 和 **11.6 µs**。完整批做到 14 µs 需要约 **1.33 TB/s** 有效权重带宽。实际耗时取决于双缓冲能否盖住计算和同步，也取决于 T=4 的寄存器压力与 smem 驻留。当前没有实测时间。

`stream` 同时修正了 gate/up 输出地址重叠和 down 多列输入布局。比较提速时应在本次构建上分别跑开关两侧。bench 会打印实际使用 bulk 的批数，便于识别回退。

### 改动文件

- `engine/src/q4d/gemv.cu`、`engine/src/q4d/gemv.hpp` — bulk 内核、静态 plan、入口检查与回退。
- `engine/src/q4d/decode.cpp`、`engine/src/q4d/decode.hpp`、`engine/src/q4d/decode_verify.cpp` — decode 和 verify 建批及发射。
- `engine/src/q4d/mtp.cpp`、`engine/src/q4d/mtp.hpp` — MTP 接入同一入口。
- `engine/microbench/gemv2_bench.cu` — 新旧内核选择、完整流式批、32 槽并集用例和逐位对照。并集用例含 16 个有效槽，检查负槽输出保留及 down 的逐列缩放。

### RTX 5090 命令

在仓库根目录用 Bash 运行。先编译，再检查正确性和 dump。

```bash
set -e
cmake -S engine -B engine/build-v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$HOME/src/llama.cpp"
cmake --build engine/build-v2 --target gemv2_bench q4d_bench q4d_spec -j

shards=("$HOME"/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
model="${shards[0]}"
bench=engine/build-v2/gemv2_bench
dump=$(mktemp -d)

for c in gate_up down gate_up_union down_union; do
  for v in 0 1; do
    Q4D_EXPERT_GEMV=$v GEMV2_DUMP="$dump/$v" "$bench" "$model" 20 "$c"
  done
  cmp "$dump/0.$c.bin" "$dump/1.$c.bin"
done
```

再测稳态时间。验收看 `stream T=1` 的每层 gate_up+down，同时记录 `stream_full` 和 T=2..4。开启时，16 层应显示 `32/32 bulk batches`。

```bash
for c in stream stream_full; do
  for v in 0 1; do
    Q4D_EXPERT_GEMV=$v "$bench" "$model" 50 "$c"
  done
done
```

下面的 ncu 命令跳过 8 次单列参考发射和 1 次 T=1 正确性发射，采集冷 L2 计时循环中的首个新内核。

```bash
for c in gate_up down; do
  sudo env PATH="$PATH" Q4D_EXPERT_GEMV=1 ncu \
    --set full --kernel-name-base demangled \
    --kernel-name 'regex:.*k_expert_gemv.*' \
    --launch-skip 9 --launch-count 1 \
    -o "gemv-v2-$c" "$bench" "$model" 1 "$c"
done
```