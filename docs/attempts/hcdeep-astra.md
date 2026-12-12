已在 worktree `attempt/hcdeep-astra` 完成代码修改。默认开启新路径，`Q4D_HC_DEEP2=0` 回退到原来的两个 kernel。

未连接服务器，未编译、未运行 GPU 对拍或计时。`git diff --check` 已通过。

## 1. 估算与设计

按每次调用的逻辑读取量估算，实际 L2 流量取决于缓存命中率。

| 项目 | T=6 原版 | T=6 新版 | T=11 原版 | T=11 新版 |
|---|---:|---:|---:|---:|
| split x 读取 | 25.56 MB | 12.78 MB | 46.86 MB | 11.89 MB |
| split 权重读取 | 2.26 MB | 2.26 MB | 2.26 MB | 2.30 MB |
| up_mix 权重读取 | 6.68 MB | 4.46 MB | 8.91 MB | 4.46 MB |
| split CTA 数 | 520 | 260 | 520 | 132 |
| up_mix CTA 数 | 192 | 128 | 256 | 128 |

### HC split

[gemv.cu:377](engine/src/q4d/gemv.cu#L377) 新增 `gemv_hc_split_deep2<R>`。

- 每两个 warp 处理两个 token，各自负责一条奇偶链。
- 每次反量化的权重复用给两个 token，每个 x 复用给 4 或 8 行。
- 寄存器双缓冲预读下一组 x，每轮展开 16 次反量化、32 次 FMA。
- 每条累加链仍为 32 步，使用 `warp_sum_multirow<R>`，最后按偶数链加奇数链合并。
- R=8 时，每 warp 的 16 个值归约由 80 次 shuffle 降至 18 次。

### HC up_mix

[kernels.cu:603](engine/src/q4d/kernels.cu#L603) 新增 `k_hc_up_mix_deep2<TOKENS>`。

- 整窗固定分两组，每组共享一份 34,816 B 权重。
- 每 CTA 32 个 warp，每 warp 负责 4 个输出维度。
- 在等待权重期间读取 P、xw、inject 并计算 sc、lo。
- 每两个 token 的 8 个 gate 一起做转置归约。T=11 时，每 warp 24 个值的归约从 120 次 shuffle 降到 27 次。
- 保持原有 sc、lo、gate、m 求和顺序，复用原 `quant_warp_q8_1`。

保留两次 kernel 发射，利用原有 PDL 保证完整 P 可见。

## 2. 模板与资源

共新增 **7 个 kernel 模板实例**。

| kernel | T | 网格 | 线程/CTA | 静态 SMEM |
|---|---|---|---:|---:|
| split `<4>` | 5–8 | 65×4 | 192–256 | 8,928 B |
| split `<8>` | 9–13 | 33×4 | 320–448 | 17,856 B |
| up_mix `<3>` | 5–6 | 64×2 | 1024 | 39,520 B |
| up_mix `<4>` | 7–8 | 64×2 | 1024 | 41,088 B |
| up_mix `<5>` | 9–10 | 64×2 | 1024 | 42,656 B |
| up_mix `<6>` | 11–12 | 64×2 | 1024 | 44,224 B |
| up_mix `<7>` | 13 | 64×2 | 1024 | 45,792 B |

按 5090 的 170 SM 估算，split 浅组需要每 SM 容纳两个 CTA 才能单波完成，深组和 up_mix 均可单波覆盖。

寄存器方面，split 使用 `__launch_bounds__(448, 2)`，up_mix 使用 `__launch_bounds__(1024)`，后者按每线程 64 寄存器预算设计。**实际 REG 和 STACK 必须以 cuobjdump 为准**，尤其关注 up_mix `<7>`。

其他改动：

- [common.hpp](engine/src/q4d/common.hpp#L53) 增加统一回退开关。
- [hc_split_bench.cpp](engine/tools/hc_split_bench.cpp) 和 [upmix_bench.cpp](engine/tools/upmix_bench.cpp) 将逐位对拍覆盖范围扩到 T=13。
- `decode_verify.cpp` 保持原调用接口，直接在两个算子的 dispatcher 中切换。
- T≤4 保持原调度。未新增 host 同步、临时显存分配、cluster bulk copy 或栈限制设置。

## 3. 预期收益

以下是基于访存和指令量的工程预估，尚无实测。

| T | split 预估 | up_mix 预估 | 两者合计 |
|---|---:|---:|---:|
| ≈6 | 3.5–5 µs | 4–5.5 µs | 7.5–10.5 µs |
| ≈11 | 5–7 µs | 5–7 µs | 10–14 µs |

若达到你的目标，T≈11 每窗可节约约 **0.93 ms**，验证 kernel 合计从 7.4 ms 降至约 6.47 ms。T≈6 可节约约 **0.51 ms**。

主要风险是深组 split 的驻留 warp 数偏少，以及 up_mix 的寄存器压力。目标是否达成需要实测确认。

## 4. 服务器验证命令

以下假设已经设置 `$M`，从仓库根目录执行。

### 编译及资源检查

```bash
export M
cmake --build engine/build -j"$(nproc)" \
  --target q4d_spec hc_split_bench upmix_bench

cuobjdump --dump-resource-usage engine/build/q4d_spec |
  c++filt |
  grep -A3 -E 'gemv_hc_split_deep2|k_hc_up_mix_deep2'
```

确认 7 个实例全部 `STACK ≤ 8 B`。

### 微基准逐位对拍

```bash
unset Q4D_HCS_R Q4D_UPMIX_OLD Q4D_UPMIX_MODE
unset Q4D_UPMIX_T5_OLD Q4D_DEEP_CHUNK_OLD

Q4D_HC_DEEP2=1 engine/build/hc_split_bench
Q4D_HC_DEEP2=1 engine/build/upmix_bench
```

检查 T=1..13 的 P、mixed、v、qm 全部 PASS。

### 完整验证

```bash
for cls in edit quote multi; do
  Q4D_HC_DEEP2=1 Q4D_VERIFY_CHECK=1 \
    engine/build/q4d_spec "$M" 64 5 \
    "@/tmp/agentp/agent_${cls}_0.txt" || exit 1
done
```

### nsys 新旧 A/B

```bash
for mode in 0 1; do
  out=/tmp/vb_hcdeep2_${mode}

  EXTRA_ENV="Q4D_HC_DEEP2=$mode" \
    bash bench/nsys_vbench.sh "$out" 30

  python3 bench/vbench_split.py "$out.sqlite" 30 \
    'hc_split|split_kernel|up_mix|upmix' |
    tee "$out.txt"
done
```

`nsys_vbench.sh` 已设置 `Q4D_NO_PDL=1` 和 `Q4D_VERIFY_BENCH=30`。

### 端到端

```bash
export Q4D_HC_DEEP2=1

bash bench/agent24.sh /tmp/agentp /tmp/agent_hcdeep2 1024
bash bench/adapt24.sh 5
```

验收要求为两个套件各 24 条全部 `GPU == GREEDY`。