已在 worktree `attempt/expertdeep-astra` 完成改动。T=5..13 的默认 v3 深验证使用新 kernel `k_expert_gemv_deep_groups`，`Q4D_EXPERT_DEEP_OLD=1` 可回退到原深窗 kernel。按要求只在本地改代码；逐位一致性和耗时目标均待 RTX 5090 验证。

### 改动与预期收益

- **路由端生成紧凑任务表。** `k_gate_router3_deep` 从已有并集槽号生成命中掩码，每条任务记录一个槽和最多 4 个升序 token 行号。gate/up 和 down 共用这张 420 字节的设备表。原有 ids、权重、并集顺序和 `umap` 的生成逻辑保留。[kernels.cu](C:/Users/lenovo/Qwen-attempts/expertdeep-astra/engine/src/q4d/kernels.cu)
- **专家端按实际任务数分条带。** CUDA graph 的网格大小固定，CTA 在 `pdl_sync()` 后读取本次任务数。这样省去每个 warp 的 `umap` 扫描，也省去给每个空槽预留整套条带的开销。1 行、2 行命中走定长路径，down 把这两类任务的激活缓存在寄存器中，跨输出行复用。[gemv.cu](C:/Users/lenovo/Qwen-attempts/expertdeep-astra/engine/src/q4d/gemv.cu)
- **共享专家按最多 4 行分块。** 每组激活完整进入 SMEM，T=13 的后 5 行也走 SMEM。代价是共享专家在 T=13 分四组读取权重，路由专家超过 4 行时也会重读权重。这项成本会影响最终收益。
- **逐位约束沿用原计算路径。** 每个输出行保留原 lane 分工、超块顺序、`warp_sum`、共享 gate/up 的双 warp 合并和 `__fmul_rn`。浅窗 kernel 与 `launch_expert<1..4>` 未改；`Q4D_FUSE=1` 配合 `Q4D_EXPERT_V3=0` 时仍先执行 SwiGLU。[decode_verify.cpp](C:/Users/lenovo/Qwen-attempts/expertdeep-astra/engine/src/q4d/decode_verify.cpp)

### 模板与资源

新增 **4 个 `__global__` 模板实例**，对应 gate/up 的 Q4_K、Q5_K 和 down 的 Q5_K、Q6_K。T=5..13 共用这四个实例。每个 CTA 为 256 线程，各格式的动态 SMEM 如下。

| | Q4_K | Q5_K | Q6_K |
|---|---:|---:|---:|
| gate/up | 28 KiB | 32 KiB | — |
| down | — | 13.5 KiB | 15.625 KiB |

每 lane 的输出累加器上限由 8 或 13 个降到 4 个。双命中 down 的激活缓存预计占 Q5_K 24 个、Q6_K 16 个 32 位寄存器；整核寄存器数和 spill 以编译产物为准。各命中分支属于同一 kernel，共用其寄存器分配。

本地 `git diff --check` 通过。CPU 侧用 648 组路由样本核对了行号打包、任务表容量及条带覆盖。T=13 从 4.876 ms 到 3.5 ms 需要约 **28%** 降幅，T=8 到 2.2 ms 需要约 **19%**；目前没有 GPU 实测数据。

### 5090 上运行

```bash
cmake --build engine/build --target q4d_spec -j
bin=engine/build/q4d_spec
args=("$M" 64 3 @/tmp/agentp/agent_edit_0.txt)

# 逐位对拍，包括两种 SwiGLU 路径
Q4D_VERIFY_CHECK=1 "$bin" "${args[@]}"
Q4D_FUSE=1 Q4D_VERIFY_CHECK=1 "$bin" "${args[@]}"
Q4D_FUSE=1 Q4D_EXPERT_V3=0 Q4D_VERIFY_CHECK=1 "$bin" "${args[@]}"

# 各 T 的整窗中位数与平均并集
for old in 1 0; do
  Q4D_EXPERT_DEEP_OLD=$old Q4D_VERIFY_BENCH=40 "$bin" "${args[@]}"
done

# 无 PDL 的专家分项。每份报告只捕获指定 T 的 10 次验证
for t in 8 13; do
  for old in 1 0; do
    out="/tmp/expert-t${t}-old${old}"
    Q4D_NO_PDL=1 Q4D_EXPERT_DEEP_OLD=$old Q4D_VB_ONLY=$t Q4D_VERIFY_BENCH=10 \
      nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \
      --force-overwrite=true -o "$out" "$bin" "${args[@]}"
    nsys stats --report cuda_gpu_kern_sum "$out.nsys-rep"
  done
done

# 核对实际寄存器与栈资源
cuobjdump --dump-resource-usage "$bin" | grep -A2 'k_expert_gemv_deep'

bench/agent24.sh /tmp/agentp /tmp/agent_out 1024
bench/adapt24.sh
```

比较 nsys 报告时，把对应专家 kernel 四个格式的 `Total Time` 相加再除以 10，就是每次验证的 40 层专家耗时。另看 `k_gate_router3_deep` 的时间差，可量出生成任务表的成本。