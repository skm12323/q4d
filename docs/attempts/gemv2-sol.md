已在 `attempt/gemv2-sol` worktree 实现 M2 int8 GEMV。接入入口是 `gemv2_quantize`、`gemv2` 和 `gemv2_batch`。本地通过了 GGUF 位映射、warp 覆盖和 `git diff --check` 检查。CUDA 编译、实卡正确性和带宽待 5090 验证。

### 实现

选用 **DP4A**。T=1 时可以直接从 GGUF 原始字节解出四路 int8 点积，无需构造 MMA tile。同一 lane 解包的权重由所有 token 列复用。每列的 warp 分工、FP32 累加顺序和跨 warp 归约顺序固定。

| 权重格式 | 线程映射 |
|---|---|
| Q8_0 | 每 8 lane 处理一个 32 元素块，每 lane 做一次 DP4A。长行由多个 warp 分摊块。 |
| Q4_K / Q5_K | 每 warp 处理一个 256 元素超块，每 lane 处理低、高各 4 个元素。Q5_K 补上第五位，最小值修正使用激活块的 `s`。 |
| Q6_K | 每 warp 处理一个 256 元素超块，每 lane 做两次 DP4A，应用对应的 16 元素有符号尺度。210 B 块中的打包字用两次 16 位读取。 |
| F32 / BF16 / F16 | 复用原 FP32 点积和跨 warp 分工。 |

每个 job 的各列共享同一个设备端选中的矩阵，路由权重和 HC 平方和可按列传入。HC 在点积侧应用每路 RMS 缩放，基准的 FP32 `row_dot` 对照采用同一规则。

**性能预期。** 大矩阵最有机会接近 1.4 TB/s。按该目标折算，LM head 约需 298 µs，GDN 投影约需 19.2 µs。HC 两组各约 2.2 MB，要达到同样带宽需约 1.6 µs，发射和归约开销更容易占主导。T=4 的提速来自权重复用，主要风险是 Q6_K 的解包与加载指令，以及 T=4/8 的寄存器压力。基准单独计 GEMV，量化在计时外完成。

### 改动文件

- [gemv.cu](C:/Users/lenovo/Qwen-attempts/gemv2-sol/engine/src/q4d/gemv.cu) 实现激活量化、DP4A 和单次发射的多 job 调度。
- [gemv.hpp](C:/Users/lenovo/Qwen-attempts/gemv2-sol/engine/src/q4d/gemv.hpp) 定义 q8_1 布局和 M2 调用接口。
- [gemv.cuh](C:/Users/lenovo/Qwen-attempts/gemv2-sol/engine/src/q4d/gemv.cuh) 提取共用的 FP32 点积和 HC 缩放。
- [gemv2_bench.cu](C:/Users/lenovo/Qwen-attempts/gemv2-sol/engine/microbench/gemv2_bench.cu) 从整份 shard1 选择真实张量，验证量化、每 job 每列的相对 L2 误差 ≤ 1e-4，以及各列与独立 T=1 结果逐位相同。
- [CMakeLists.txt](C:/Users/lenovo/Qwen-attempts/gemv2-sol/engine/CMakeLists.txt) 添加 `gemv2_bench` 目标。

### 5090 编译与测试

```bash
cmake -S engine -B engine/build-m2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$HOME/src/llama.cpp"
cmake --build engine/build-m2 --target gemv2_bench -j

MODEL=$(ls "$HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/"*00001-of-00002.gguf)
flock "$HOME/gpu.lock" engine/build-m2/gemv2_bench "$MODEL" 20

flock "$HOME/gpu.lock" compute-sanitizer --tool memcheck --error-exitcode 1 \
  engine/build-m2/gemv2_bench "$MODEL" 1 lm_head
```

全量运行会报告七组形状在 T=1/2/4/8 的冷缓存耗时、有效带宽和相对逐列运行的加速比，正确性通过时以 `gemv2 PASS` 结束。