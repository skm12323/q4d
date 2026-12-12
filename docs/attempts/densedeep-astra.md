已在 worktree `attempt/densedeep-astra` 完成修改。两个新路径默认开启，可独立回退。未连接服务器，未编译、对拍或计时，`git diff --check` 已通过。

## 1. 估算与设计

按仓库记录的 UD-Q4_K_XL 张量格式，主要稠密投影是 Q8_0。

- 40 层主投影权重约 **1.36 GB**。
- T=12 时，每个 Q8_1 块按 32 B 量化值和 4 B 缩放值计算，原路径有效激活读取约 **17.32 GB**。
- 新路径按输入投影 R=4、输出投影 R=2 计算，降至 **5.46 GB，减少 68.5%**。
- 约 38.5 亿次 `dp4a` 仍需执行，点积算术量不变。

路由原来每行需要 240 次排序 shuffle，以及两轮 64 项秩比较。新路径改为 8 轮选择，每轮一次 warp 最大值归约和一次最小编号归约。并集首次命中查找由最长 103 项线性扫描改为位图与前缀计数。

## 2. 代码改动

### 稠密投影

[gemv.cu](engine/src/q4d/gemv.cu#L958) · [gemv.hpp](engine/src/q4d/gemv.hpp) · [decode_verify.cpp](engine/src/q4d/decode_verify.cpp#L198)

新增 `k_gemv2_dense_deep<T, IN, MIXED>` 和 `gemv2_dense_deep()`。

| 路径 | R | WPR | 每 CTA 输出行 | T=13 累加器/线程 |
|---|---:|---:|---:|---:|
| Q8_0，2048，普通批 | 4 | 2 | 8 | 52 |
| Q8_0，4096 | 2 | 4 | 2 | 26 |
| Q4_K / Q5_K / Q6_K，2048 | 2 | 1 | 8 | 26 |
| Q4_K / Q5_K / Q6_K，4096 | 2 | 2 | 4 | 26 |
| BF16 索引投影，2048 | 1 | 2 | 2 | 13 |

混合 K 量化批中的 Q8_0 也使用 R=2。

- 共 36 个 kernel 模板实例，覆盖 9 个 T、2 个输入维度、2 种批次类型。
- 每 CTA 128 线程，静态 SMEM 最大 832 B，无动态 SMEM。
- 普通路径 `launch_bounds` 最小驻留块数为 6 / 4，分别对应 T≤8 和 T≥9。混合 K 路径为 3。
- GDN 普通输入批为 1544 CTA，输出投影为 1024 CTA。
- 保留原 lane 分工、超块遍历、乘加舍入和跨 warp 合并顺序，继续使用 `warp_sum_multirow`。
- 未支持的格式或布局整批回退。T≤4、LM head、专家 kernel 保持原路径。

### 深路由

[kernels.cu](engine/src/q4d/kernels.cu#L2980)

新增 `k_gate_router4_deep`。

- 网格 `(32, ceil(T/3)) × 512`，T=12 时由 96 增至 128 CTA。
- 动态 SMEM 24 KiB，另有约 3 KiB 静态 SMEM。
- 复用原 F32 logits 点积与 softmax 归约代码。
- 在完整 FP32 softmax 概率上选择 top-8，同值取最小专家编号。
- 通过每个专家的 token 命中位图、`__ffs`、ballot 和 popcount，恢复原先的首次出现槽序。
- 支持 Deep2 masks 和旧版四命中分组任务表。

两个路径都保留 PDL 权重预取及 `pdl_sync()`，没有给推理路径新增 host 同步、cluster bulk copy 或栈设置。

### 独立检查

新增 [deep_check.cpp](engine/tools/deep_check.cpp) 和可选 CMake 目标 `deep_check`。

无需加载模型，覆盖 T=5..13、四种量化格式、BF16、输出填充区、随机路由、全同值、跨组同值、概率下溢、并集顺序及两种任务表。

## 3. 预期收益

以下是估算，尚无 GPU 实测。

| 项目 | 原耗时 | 预期 |
|---|---:|---:|
| T≈5 稠密 | 1383 µs | 争取持平或降低 |
| T≈8 稠密 | 1584 µs | 目标 1350 µs，存在未达标风险 |
| T≈12 稠密 | 2163 µs | 目标约 1650 µs |
| T≈12 路由 | 585 µs | 目标 360 µs |

以 T≈5 的 1383 µs 作为固定成本，假设额外耗时按激活读取比例缩放，T≈12 的粗算结果为 `1383 + 780 × 0.315 ≈ 1629 µs`。这个估算偏乐观，实际还受寄存器驻留、L1 命中率和点积吞吐影响。

**实际 REG、STACK、逐位一致性及性能均待 5090 验证。** 尤其需要检查 T=12/13 的 R=4 实例。

## 4. 建议运行命令

在仓库根目录执行，沿用你的 `$M`。

### 编译及资源检查

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j --target q4d_spec deep_check

cuobjdump --dump-resource-usage engine/build/q4d_spec \
  | c++filt \
  | grep -A4 -E 'k_gemv2_dense_deep|k_gate_router4_deep'
```

检查所有新实例 `STACK ≤ 8 B`。

### 独立逐位检查

```bash
Q4D_EXPERT_DEEP2=1 engine/build/deep_check
Q4D_EXPERT_DEEP2=0 engine/build/deep_check
```

### 模型逐位对拍

`q4d_spec` 只读取一个提示参数，因此三个提示应逐个运行。

```bash
for c in edit quote multi; do
  Q4D_VERIFY_CHECK=1 engine/build/q4d_spec \
    "$M" 64 5 "@/tmp/agentp/agent_${c}_0.txt" || break
done
```

### 固定窗口与 nsys 四组消融

```bash
Q4D_VERIFY_BENCH=30 engine/build/q4d_spec \
  "$M" 64 5 @/tmp/agentp/agent_edit_0.txt

export M
for d in 0 1; do
  for r in 0 1; do
    out=/tmp/vb_d${d}_r${r}
    EXTRA_ENV="Q4D_DENSE_DEEP=$d Q4D_ROUTER_DEEP4=$r" \
      bash bench/nsys_vbench.sh "$out" 30
    python3 bench/vbench_split.py "$out.sqlite" 30 \
      'k_gemv2_dense_deep|k_gate_router[34]_deep'
  done
done
```

新 kernel 名称兼容现有 `gemv2` 和 `router` 分类正则。

### 端到端

```bash
engine/build/q4d_spec "$M" 256 5 @/tmp/agentp/agent_edit_0.txt

bash bench/agent24.sh /tmp/agentp /tmp/agent_dense4
bash bench/adapt24.sh 5
```

### 完整回退

```bash
export Q4D_DENSE_DEEP=0
export Q4D_ROUTER_DEEP4=0
```

两个开关互相独立，方便定位性能变化或逐位差异。