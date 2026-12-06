已在 `attempt/gdncl-sol` worktree 实现。默认每个 value 头使用 4 个 CTA，每层共 128 个 CTA，每个 256 线程。`Q4D_GDN_CLUSTER=0` 回退到原融合 kernel，`2` 和 `8` 可用于对照。

- 每个 CTA 将自己负责的状态行保存在寄存器中，逐行推进。各 CTA 独立重算 q/k 卷积和 L2 归一化。q/k 历史仅由 `h < GDN_HK` 的 rank 0 写入，v 历史按通道各写一次。五槽环的写入目标始终避开当前读槽。 [kernels.cu](C:/Users/lenovo/Qwen-attempts/gdncl-sol/engine/src/q4d/kernels.cu:629)
- RMSNorm 通过 DSMEM 交换原有四个 warp 的分片，保留蝶形顺序和 `w=0..3` 的累加顺序。8 CTA 档先将相邻的两个 16 通道分片拼回原来的 32 通道 warp，再做归约和 q8_1 量化。状态快照写入与 cluster barrier 等待重叠。 [kernels.cu](C:/Users/lenovo/Qwen-attempts/gdncl-sol/engine/src/q4d/kernels.cu:717)
- 启动辅助函数在一次 `cudaLaunchKernelEx` 调用中设置 cluster 维度、跨 SM 分散调度偏好和 PDL。设备端先执行 `pdl_sync()`，再读上游数据。单行和多行继续走现有的 graph capture 入口。 [launch.cuh](C:/Users/lenovo/Qwen-attempts/gdncl-sol/engine/src/q4d/launch.cuh:33) · [NVIDIA CUDA PDL 文档](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)

**预期耗时**为默认 4 CTA 档、30 层合计、无 PDL 的估算。预算按约 50 µs 固定开销、每行约 75 µs 推算。

| T | 原版 µs | 预期 µs |
|---:|---:|---:|
| 1 | 208 | ~125 |
| 2 | 335 | ~200 |
| 3 | 460 | ~275 |
| 4 |  | ~350（外推） |

本地 `git diff --check` 通过，并静态核对了三档的快照写入归属、槽位回绕和 RMSNorm 分组。原融合 kernel 函数体逐字节保留。未连接你的服务器。CUDA 编译、graph 执行、五类缓冲区的逐位对拍和计时待 5090 验证。

**5090 上从仓库根目录运行**

```bash
set -euo pipefail
export M="${M:-$HOME/models/mtp-ft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
unset Q4D_GDN_FUSED Q4D_GDN_CLUSTER Q4D_NO_PDL Q4D_NO_GPULOOP Q4D_NO_GRAPH
log=$(mktemp -d)

cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$HOME/src/llama.cpp"
cmake --build engine/build --target q4d_bench q4d_spec -j

# 只比较生成文本，去掉末尾分隔线和计时行。
for c in 0 4 2 8; do
  Q4D_GDN_CLUSTER=$c flock "$HOME/gpu.lock" \
    engine/build/q4d_bench "$M" 256 >"$log/bench-$c.txt"
  cmp <(head -n -2 "$log/bench-0.txt") <(head -n -2 "$log/bench-$c.txt")
done

# 每档的 9 组都要同时通过两项一致性检查。
for c in 4 2 8; do
  Q4D_GDN_CLUSTER=$c bash bench/m4_suite.sh | tee "$log/m4-$c.txt"
  test "$(grep -c '(GPU == GREEDY).*(SPEC == GREEDY)' "$log/m4-$c.txt")" -eq 9
done

# d=1/2/3 对应验证 T=2/3/4，各次也包含 T=1 参考解码。
for c in 0 4; do
  for d in 1 2 3; do
    Q4D_GDN_CLUSTER=$c bash bench/nsys_verify.sh "$d" "$log/gdn-$c-d$d" gdn
  done
done
```