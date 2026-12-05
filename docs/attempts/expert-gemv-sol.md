已在 `attempt/expert-gemv-sol` worktree 完成修改。本地通过了 `git diff --check` 和行覆盖、尾块、并集索引检查。CUDA 编译、逐位结果和性能待 RTX 5090 验证。

- [gemv.cu](C:/Users/lenovo/Qwen-attempts/expert-gemv-sol/engine/src/q4d/gemv.cu) 增加专家快路径。`gate_up` 每 CTA 8 行、每 warp 1 行。`down` 每 CTA 24 行、每 warp 3 行，展开两个超块，T≤4 时三行复用激活。每个 CTA 用 `cp.async` 把权重搬入共享内存，供所有列复用。满块平均每 lane 分别发出 **36 B** 和 **33 B** 的权重读取，最多 **48 B**。Q4_K 和 Q5_K 超块分别是 144 B 和 176 B，入口同时检查基址和专家步长的 16 B 对齐。
- [gemv2_bench.cu](C:/Users/lenovo/Qwen-attempts/expert-gemv-sol/engine/microbench/gemv2_bench.cu) 增加 `gate_up_union` 和 `down_union`。两个 case 都有 32 槽、20 个有效专家，计时覆盖 T=2、3、4。新增旧通用路径逐位对照，并用哨兵值检查空槽未写入。

每行的 lane 分工、超块累加顺序、FP32 运算和 warp 归约顺序均保留，按设计应与旧版逐位相同。接口、decode 和 verify 调用保持原样，`gemv2` 继续使用普通 stream 发射。

按权重流达到约 1.4 TB/s、固定开销 1–2 µs 估算，T=1 的 cold-L2 时间预算为 `gate_up` **约 9–11 µs**，`down` **约 6–7 µs**。主要风险是 T=4 的寄存器压力，以及批量 kernel 的共享内存和寄存器占用对稠密 job 的影响。稠密单 job 保留独立的旧路径，稠密批量吞吐需要与旧版实测比较。

```bash
MODEL=/path/to/shard1.gguf
cmake --build engine/build --target gemv2_bench q4d_spec -j
engine/build/gemv2_bench "$MODEL" 20
engine/build/q4d_spec "$MODEL" 256 3
```

全量基准覆盖四个 MoE case 和五个稠密回归形状。检查 `bits OK`、`legacy bits OK`、并集的 `skipped OK` 和 `rel_L2 ≤ 1e-4`。端到端检查 `SPEC == GREEDY`。