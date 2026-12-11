P3b 已在 `attempt/expertpipe-sol` worktree 实现。T=1..4 默认使用四级搬运，`Q4D_EXPERT_PIPE=0` 回退到原来的 256 线程双缓冲。

- 每个 CTA 用 128 线程，启动时最多发出四笔权重搬运。短条带一次发完，长条带只在回收槽位时做块级同步。条带数按 SM 数和共享内存预算计算，共享专家和标量任务排在并集空槽之前。[gemv.cu](/C:/Users/lenovo/Qwen-attempts/expertpipe-sol/engine/src/q4d/gemv.cu:999)
- 每个输出沿用原来的 lane 分工、点积累加、`warp_sum` 和 `y_scale` 乘法。路由、`umap`、激活和权重的读取都在 `pdl_sync()` 之后，`skip_neg` 继续跳过空槽。融合路由需要 256 线程，走双缓冲路径。[gemv.cu](/C:/Users/lenovo/Qwen-attempts/expertpipe-sol/engine/src/q4d/gemv.cu:1128)
- `expert_bench` 的 `old` 和 `new` 两列使用同一算术配置，比较双缓冲与四级流水。计时覆盖 `8T` 个活跃专家，对拍额外覆盖双命中、零命中和负槽。[expert_bench.cpp](/C:/Users/lenovo/Qwen-attempts/expertpipe-sol/engine/tools/expert_bench.cpp:131)

**预期时间**按每层权重字节数和目标带宽 1.30 TB/s 折算，单位为 µs/层。

| 阶段 | T=1 | T=2 | T=3 | T=4 |
|---|---:|---:|---:|---:|
| gate/up Q4_K | 9.0 | 16.2 | 23.5 | 30.8 |
| gate/up Q5_K | 10.6 | 19.5 | 28.3 | 37.2 |
| down Q5_K | 5.3 | 9.7 | 14.2 | 18.6 |
| down Q6_K | 6.2 | 11.4 | 16.7 | 22.0 |

若 gate/up Q4_K + down Q5_K 达到表中带宽，按给定基线和 40 层折算，T=1 每步约省 **195 µs**，T=4 约省 **774 µs**。本地通过了 `git diff --check` 和条带覆盖、槽位回收、共享内存边界的逻辑检查。CUDA 编译、逐位对拍和实测耗时待 RTX 5090 验证。

**5090 验证命令**

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j"$(nproc)" --target expert_bench q4d_spec

Q4D_EXPERT_PIPE=1 engine/build/expert_bench
Q4D_EXPERT_PIPE=1 Q4D_EXPERT_ALLROWS=1 engine/build/expert_bench

for pipe in 0 1; do
  Q4D_EXPERT_PIPE=$pipe bash bench/m4_suite.sh engine/build/q4d_spec A
  Q4D_EXPERT_PIPE=$pipe bash bench/adapt24.sh 3 engine/build/q4d_spec
done
```

第二次微基准跑全行口径，可与题给基线对照。需要拆分专家耗时时，可跑无 PDL 的 nsys A/B。

```bash
for pipe in 0 1; do
  Q4D_EXPERT_PIPE=$pipe bash bench/nsys_verify.sh 2 "/tmp/expert-pipe-$pipe" k_expert_gemv
done
```