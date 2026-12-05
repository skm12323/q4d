已在 `attempt/hc-sol` worktree 完成。**T=2–4 默认复用权重，T=1 默认使用原来的两段内核。** 设置 `Q4D_HC_FUSE=1` 可启用单行融合。`git diff --check` 通过，未连接服务器、编译或运行 GPU 测试。

### 改动与设计

| 路径 | 线程映射与驻留 |
|---|---|
| 多行 down | 256 线程/CTA，每块负责一路 split-K 的 4 个输出行。每个输出仍由两个 warp 处理偶数和奇数 Q8 块。每个 lane 解包一次权重，在寄存器里更新 T 份累加器。[gemv.cu](/C:/Users/lenovo/Qwen-attempts/hc-sol/engine/src/q4d/gemv.cu:115) |
| 多行 up_mix | 64 个 CTA，每块 1024 线程、32 个输出通道。权重在寄存器里供 T 行复用，各行的 `lo` 放在共享内存，分别计算门控并用原 warp 量化函数写出 `q8_1`。[kernels.cu](/C:/Users/lenovo/Qwen-attempts/hc-sol/engine/src/q4d/kernels.cu:161) |
| 单行融合 | 128 个 CTA，每块 512 线程、约 18.2 KiB 共享内存。每块计算两个 down 输出，再处理 16 个 up 通道。`cp.async` 在 PDL wait 前搬运不可变的 up 权重。CTA 有限等待，最后到达的 CTA 补算已退出的 tile，因此正确性无需整张网格同时驻留。相邻两个 tile 汇合后仍由一个 warp 量化 32 个通道。[kernels.cu](/C:/Users/lenovo/Qwen-attempts/hc-sol/engine/src/q4d/kernels.cu:272) |

多行和融合都保留了原有 lane 分工、FP32 累加、warp 归约和量化顺序，**设计上逐位一致，待 5090 对拍确认**。融合工作区在捕获前分配，完成状态在内核内复位。调用点已接到贪心和 `T=1` 验证路径。[decode.cpp](/C:/Users/lenovo/Qwen-attempts/hc-sol/engine/src/q4d/decode.cpp:240) · [decode_verify.cpp](/C:/Users/lenovo/Qwen-attempts/hc-sol/engine/src/q4d/decode_verify.cpp:90)

微基准覆盖全部 81 组真实权重、`T=1–4`、256/260 行 down，以及两次 Graph 重放。它逐位检查 `P`、`v`、`mixed` 和 `q8_1`，融合版检查后三项。计时分别报告独立的 `split`、`up_mix`、成对连续发射和单行融合。按给定基线，验收目标是 **T=3 成对发射约 ≤1.00 ms/81 次，T=1 融合约 0.405–0.486 ms/81 次**。主要性能风险是多行 up 的寄存器压力，以及融合的原子汇合和补算尾部。[hc_bench.cpp](/C:/Users/lenovo/Qwen-attempts/hc-sol/engine/tools/hc_bench.cpp) · [CMakeLists.txt](/C:/Users/lenovo/Qwen-attempts/hc-sol/engine/CMakeLists.txt:35)

### 5090 上运行

```bash
B=engine/build-hc
MODEL=/path/to/shard1.gguf
cmake -S engine -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$HOME/src/llama.cpp"
cmake --build "$B" --target hc_bench q4d_diff q4d_spec -j

flock "$HOME/gpu.lock" "$B/hc_bench" "$MODEL" 100
flock "$HOME/gpu.lock" env Q4D_NO_PDL=1 "$B/hc_bench" "$MODEL" 100
flock "$HOME/gpu.lock" env Q4D_NO_PDL=1 Q4D_HC_LEGACY_ROWS=1 \
  "$B/hc_bench" "$MODEL" 100
flock "$HOME/gpu.lock" "$B/hc_bench" "$MODEL" 100 --hot

for fuse in 0 1; do
  flock "$HOME/gpu.lock" env Q4D_HC_FUSE="$fuse" \
    "$B/q4d_diff" "$MODEL" 16
  for depth in 1 2 3; do
    flock "$HOME/gpu.lock" env Q4D_HC_FUSE="$fuse" \
      Q4D_SUBVOCAB=engine/data/sub64k_p1.i32 \
      "$B/q4d_spec" "$MODEL" 256 "$depth"
  done
done
```

验收时核对 `hc_bench` 的 `bitwise match`、`q4d_diff` 的 `argmax agreement: 16 / 16`，以及 `q4d_spec` 的 `SPEC == GREEDY`、`GPU == GREEDY` 和完整输出长度。