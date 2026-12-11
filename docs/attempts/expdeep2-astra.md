已在 `attempt/expdeep2-astra` 完成代码改动。T=5..13 默认使用 `k_expert_gemv_deep_groups2`，`Q4D_EXPERT_DEEP2=0` 回到原四命中任务表，`Q4D_EXPERT_DEEP_OLD=1` 保留原义。T≤4 的 kernel 和启动路径未改。按要求只做了本地静态检查，**逐位对拍和 38／55 µs 目标均待 RTX 5090 验证**。

### 耗时依据与预期收益

按给定平均并集、Q4_K gate/up、共享专家权重只读一次估算。down 的区间两端分别对应 Q5_K 和 Q6_K。

| 每层 | gate/up 权重 | down 权重 | 1.7 TB/s 时 gate/up + down | 若实效达到 1.4 TB/s |
|---|---:|---:|---:|---:|
| T=6 | 32.43 MB | 19.57–23.13 MB | 19.1 + 11.5–13.6 µs | 37.1–39.7 µs |
| T=12 | 45.40 MB | 27.50–32.60 MB | 26.7 + 16.2–19.2 µs | 52.1–55.7 µs |

达到目标要求 T=6 的权重实效带宽为 **1.37–1.46 TB/s**，T=12 为 **1.33–1.42 TB/s**。旧实现每多拆一条路由任务，每层就多请求约 1.90–2.04 MB 权重；T>8 时共享专家分成两组，还会多请求 3.34 MB。平均并集不能推出拆组数或 L2 命中率，因此没有把这些请求全部计为 DRAM 节省。

### 改动与逐位设计

- **每个专家的每段权重只发一次 bulk copy。** 路由尾部直接按并集槽写 `uint16_t` 命中位图。CTA 搬入连续输出条带，超过四个命中时在同一份 SMEM 权重上分批计算；共享专家也跨完整窗口复用条带。任务表仍为 420 B，新增全局缓冲为 **0 B**。[任务表](C:/Users/lenovo/Qwen-attempts/expdeep2-astra/engine/src/q4d/gemv.hpp:84) · [路由写表](C:/Users/lenovo/Qwen-attempts/expdeep2-astra/engine/src/q4d/kernels.cu:2935)
- **down 的四个输出行共做六次 shuffle，单命中也受益。** 同一 warp 保留每行原来的 lane 部分和、超块遍历和 FMA 顺序，只把四棵归约树映射到不同 lane。前两级显式保留左右操作数次序，最后由连续线程写回 32 个输出。gate/up 对两行做同类归约，10 次 shuffle 降到 5 次。共享 gate/up 沿用原双 warp 分区、`t*8+warp` 部分和与加法次序，标量门控复用原计算函数。[归约](C:/Users/lenovo/Qwen-attempts/expdeep2-astra/engine/src/q4d/gemv.cu:1850) · [专家 kernel](C:/Users/lenovo/Qwen-attempts/expdeep2-astra/engine/src/q4d/gemv.cu:1972)
- **默认 SwiGLU 只写下游消费的 q8_1。** 激活与量化调用原函数。T=6／12 每层分别省下 108／216 KiB 的 FP32 写入。`Q4D_FUSE=1` 仍在 down 内算 SwiGLU。所有任务表、激活和权重读取都在 `pdl_sync()` 之后，搬运使用 `.shared::cta`，没有跨 CTA 等待或新增 host 同步。[验证调用处](C:/Users/lenovo/Qwen-attempts/expdeep2-astra/engine/src/q4d/decode_verify.cpp:268)

### 资源、波次与尾部

新增 **4 个专家全局模板实例**，即 gate/up Q4_K、Q5_K 和 down Q5_K、Q6_K。每 CTA 256 线程。动态 SMEM 分别为 **28、32、13.5、15.625 KiB**。SwiGLU 有写／省略 FP32 输出两个实例。路由 down 最多同时持有 16 个输出部分和，双命中激活缓存按源代码计为 Q5_K 24 个、Q6_K 16 个 32 位值。实际整核寄存器数和 spill 用下面的 `cuobjdump` 查。

网格预算按 `14 + 2*T` 个专家设置，相邻 CTA 处理同一矩阵的相邻条带。T=6 的 gate/up、down 分别发 **1793／1792 CTA**，T=12 发 **2561／2560 CTA**。实际并集较小时余块早退，较大时按固定网格跨步补齐。[启动配置](C:/Users/lenovo/Qwen-attempts/expdeep2-astra/engine/src/q4d/gemv.cu:2208)

按 170 SM、Q4_K gate/up 驻留 3 CTA/SM、down 驻留 4 CTA/SM 估算：

- gate/up 每 CTA 可发 18 KiB 权重，每 SM 名义在途上限从旧双缓冲的 36 KiB 增至 **54 KiB**。按平均并集算，T=6／12 的有效工作量约 **3.47／4.85 波**。
- down 每 SM 名义在途上限为 **44／52.5 KiB**，有效工作量约 **2.60／3.63 波**。这里的收益主要取决于归约和写回降指令。热专家有多个命中批次，同一波内的 CTA 耗时仍会不均。

本地 `git diff --check` 通过。符号检查比对了归约树的有序操作数，并穷举了 T=5..13 的 **16,343 个非空行掩码**、**1,170 组网格覆盖**和共享专家的双 warp 输出映射。

### RTX 5090 上运行

从仓库根目录运行，`M` 指向模型。显式设置旧的 `GVAR`、`SHT`、`GWMUL` 或 `SMUL` 会选择对应的旧调优实现，A/B 前先清掉。

```bash
export M
unset Q4D_EXPERT_GVAR Q4D_EXPERT_SHT Q4D_EXPERT_GWMUL Q4D_EXPERT_SMUL Q4D_EXPERT_DEEP_OLD
cmake --build engine/build --target q4d_spec -j
bin=engine/build/q4d_spec
code=$(head -n 1 bench/prompts/adapt_code.txt)

cuobjdump --dump-resource-usage "$bin" | grep -A3 'k_expert_gemv_deep_groups2'

for p in @/tmp/agentp/agent_{edit,quote,multi}_0.txt "$code"; do
  Q4D_EXPERT_DEEP2=1 Q4D_VERIFY_CHECK=1 "$bin" "$M" 64 5 "$p" || exit 1
done
Q4D_EXPERT_DEEP2=1 Q4D_FUSE=1 Q4D_VERIFY_CHECK=1 \
  "$bin" "$M" 64 5 @/tmp/agentp/agent_edit_0.txt

for mode in 0 1; do
  Q4D_EXPERT_DEEP2=$mode Q4D_VERIFY_BENCH=20 "$bin" "$M" 64 5 "$code"
  out="/tmp/vbench-deep2-$mode"
  EXTRA_ENV="Q4D_EXPERT_DEEP2=$mode" bash bench/nsys_vbench.sh "$out" 20
  python3 bench/vbench_split.py "$out.sqlite" 20
done

Q4D_EXPERT_DEEP2=1 "$bin" "$M" 64 5 @/tmp/agentp/agent_edit_0.txt
Q4D_EXPERT_DEEP2=1 bash bench/agent24.sh /tmp/agentp /tmp/agent_deep2 1024
Q4D_EXPERT_DEEP2=1 bash bench/adapt24.sh
```

`vbench_split.py` 的 `exp_grp` 是 40 层两个专家 kernel 的合计。验收线为 **T=6 ≤ 1520 µs，T=12 ≤ 2200 µs**；`swiglu` 单列。最后一次单提示运行同时检查 `SPEC == GREEDY` 和 `GPU == GREEDY`，两套 24 条基准检查各类均为 `GPU == GREEDY 8/8`。