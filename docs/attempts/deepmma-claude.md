# 深验证 int8 mma（Claude 版）— 稠密 GEMV（Q8_0）+ LM head（Q6_K）

分支 `attempt/deepmma-claude`。**已在服务器上编译通过**（只编译、未运行；`q4d_spec` 目标无错误）。专家部分**未做**（见“未做 / 风险”）。

## 第二版（f436de5 / 88d7231）：修浅路径变慢

第一版（7cec13c）实测：一致性三种模式都过、KL 可接受、深验证变快（T=13 15142 → 13562 µs），但**浅路径明显变慢**（T=2 4287 → 4868，T=3 5279 → 6374，T=4 6079 → 7318 µs；24 题基准 −15%）。原因是 dp4a 版用“每 8 lane 一块 + 组内 reduce-scatter”求块整数，每 8 块每列要 7 次 shfl + 14 次 select + 带谓词的 8 次读，在小 T 下受指令数限制（Q6_K head 的解包也被重复做）。

第二版**规范运算顺序完全不变**（lane L 仍持有块 `32(i·wpr+p)+L` 的链，树与分区顺序不变），所以 mma 路径一行没改、逐位一致性的论证不变；只重写了 dp4a 实现：
- **lane 拥有整块**：lane L 自己用 8 次链式 dp4a 求块 `base+L` 的 32 值整数和（无 shfl），再 `fmaf` 进自己的累加器；Q6_K 的 lane 自己解包本块 8 个字，`I = s_lo·(前 4 字 dp4a) + s_hi·(后 4 字 dp4a)`。
- **行窗口进 SMEM**：warp 用 8B 合并读把本行的 32 块窗口（Q8_0 1088 B；Q6_K 4 个超块 840 B）拷进每 warp 的 SMEM（1104 B），各 lane 再从 SMEM 读自己的块（8 次 32 位读 + 1 次 16 位读 + 8 次 funnel，无分支）。行不满足 8B 对齐时退回直接全局读（同一算术）。
- **第一个窗口在 `pdl_sync` 之前读进 SMEM**（权重是静态的，与原来的 L2 预取一样放在 wait 之前），wait 之后只剩激活一次全局延迟。
- **激活**：T ≥ 3 且 `T·nx ≤ 256` 时整个 CTA 把 qx 一次拷进 SMEM（≤ 10 KB），各 lane 从 SMEM 读自己的块；T ≤ 2 直接从 L1 读（省一次 `__syncthreads`）。
- 指令数（每 32 块每 lane）：Q8_0 权重约 25 条 + 每列 5 次读 + 8 dp4a + 3 浮点；旧版 `dp_q8_0` 为 8 × (3 次权重读 + 每列 6 条)。T=4 约 95 条 vs 旧版 约 216 条，T=1 约 45 vs 72。L1 扇区量（T=4）约为旧版的 40%。
- `k_gemv2` 的 `__launch_bounds__` 最小块数 8 → 4（8 超出 sm_120 每 SM 1536 线程的范围，ptxas 一直忽略它；新代码在 T=3 时因此涨到 74 寄存器、只能驻留 3 个 CTA）。现在所有 T 封顶 64 寄存器、每 SM 4 个 CTA；如要对比可 `-DQ4D_GEMV2_MINB=3`。


## 改动文件

| 文件 | 内容 |
|---|---|
| `engine/src/q4d/gemv.cu` | 统一块整数算术（`dp_q8_0_canon`、`dp_q6_K_canon`、`q8_rs8`、`warp_sum_rev`）；mma kernel `k_gemv2_mma<T>`（T=4..13）；`k_gemv2` 主体抽成 `gemv2_job<T>(j, block, canon)`，job 定位抽成 `gemv2_find_job<MMA>`；主机端 `gemv2_mma_mode / gemv2_mma_blocks / gemv2_mma_min_t`、`launch_gemv2_mma` |
| `engine/src/q4d/gemv.hpp` | `Gemv2Args::mblock0`（mma kernel 的块前缀）；`gemv2_batch(..., int mma_total = 0)`；`gemv2_mma_mode()`、`gemv2_mma_blocks()` 声明 |
| `engine/src/q4d/decode.hpp/.cpp` | `Batch2::mtotal`；`make_batch2` 同时填 `mblock0` / `mtotal` |
| `engine/src/q4d/decode_verify.cpp` | 深验证 attn 投影批量调用传 `bv_attn_[il].mtotal` |

out 投影（`jv_out_`）与 LM head（`jv_head_`）走 `verify_dense → gemv2(j, T)`（单 job），由 `gemv2()` 自行判断是否走 mma，不用改调用方。

## 开关

- `Q4D_MMA=1`（默认）：统一算术 + T ≥ `Q4D_MMA_MIN_T`（默认 5，最小 4）时稠密 Q8_0 / Q6_K head 走 mma kernel。
- `Q4D_MMA=2`：统一算术，但不用 mma（全部 dp4a；用来单独看统一算术本身的开销和一致性）。
- `Q4D_MMA=0`：完全回到旧算术与旧 kernel（`dp_q8_0` / `dp_q6_K`，无 mma）。
- 编译期 `-DQ4D_MMA_MINB=N`：mma kernel 的 `__launch_bounds__` 最小块数（默认 2，即 ≤128 寄存器）。

## 统一算术（规范顺序）——为什么逐位一致

对 Q8_0（XM_PLAIN）和 Q6_K，`nx = in/32` 个 q8_1 块，`wpr = gemv2_wpr`（与原来一样：Q8_0 in=2048 → 2，4096 → 4；Q6_K in=2048 → 1）：

1. `I(b)` = 第 b 个 32 值块的**精确整数点积**。Q8_0：32 个 int8×int8 之和；Q6_K：`s_lo·Σ(前 16) + s_hi·Σ(后 16)`（两个子块尺度先乘在整数上）。整数加法与顺序无关，dp4a+shfl 与 mma 得到同一个值。
2. 叶 `(p, L)`（p < wpr，L < 32）= 链 `acc = fmaf(d_w·d_x, (float) I(b), acc)`，acc 初值 0，`b = 32(i·wpr + p) + L`，i 递增（Q6_K 的 d_w 是超块的 d）。`d_w·d_x` 一律用 `__fmul_rn`，避免编译器把它和别的运算合并。
3. 分区和 `T_p = N(32, 0)`，`N(1,a)=叶 a`，`N(n,a) = N(n/2,a) + N(n/2,a+n/2)`，也就是 warp 内按 xor 1/2/4/8/16 做蝶形（`warp_sum_rev`）。
4. 行和 = `((T_0 + T_1) + T_2) + …`，最后按需 `__fmul_rn(·, y_scale)`，写入时 `y = s` 或 `y += s`（与原来一样）。

**dp4a 版（T=1、浅验证 T=2..4、Q4D_MMA=2 或不适用 mma 的 job）**：lane L 自己用 8 次链式 dp4a 求块 `base+L` 的 `I`（第二版，见上），按第 2 步做链，再按第 3、4 步归约（沿用原来的 `red[]` 跨 warp 顺序）。

**mma 版（深验证）**：一个 CTA 算 16 个输出行 × 全部 T 列（T ≤ 8 用一个 n8 片，T > 8 用两个），8 个 warp = wpr 个分区 × KS = 8/wpr 个子树。warp (p, j) 负责分区 p 的连续叶 `[j·SZ, (j+1)·SZ)`（SZ = 32/KS），每个块：
- Q8_0：一条 `mma.sync.m16n8k32.row.col.s32.s8.s8.s32`；块内 k 的排列可以任选，只要 A、B 一致：lane (g, tig) 的 a0/a2 取第 g 行块内字节 `[8tig, 8tig+8)`，a1/a3 取第 g+8 行，b0/b1 取激活 `qs[2tig]`、`qs[2tig+1]`。权重 8 字节从 4B 对齐处读 3 个字再 funnel-shift 拼出（块只保证 2B 对齐）。
- Q6_K：两条 `m16n8k16`（lo 用第 tig 个字，hi 用第 4+tig 个字），整数结果乘子块尺度再相加得到 `I`。KS=8 时一个 warp 的 4 个叶正好是一个超块半边的 4 个 q8_1 块，ql/qh/尺度只读一次（比按块读少约 2.7 倍）。
- 然后 `fmaf(__fmul_rn(d_w, d_x), (float) I, acc)`，与 dp4a 版的链是同一组运算。

warp 内按 N(·) 递归在寄存器里加成 `N(SZ, j·SZ)`，写 SMEM 后由 `tid < 16·T` 的线程按树的上层（`mma_xnode`）和分区顺序加完、写出。所有浮点运算的操作数与顺序都和 dp4a 版一一对应（加法交换律保证蝶形中两侧 lane 结果相同），所以 **任一 T 的第 r 行与 T=1 逐位相同**，`Q4D_VERIFY_CHECK=1` 应该通过。

**仍沿用旧算术的路径（保持一致的理由）**：
- 共享专家 Q8_0 在专家 kernel（`k_expert_gemv`、`k_expert_gemv_deep`）里仍用 `dp_q8_0` / `dp_q8_0_deep`，T=1..13 都是旧算术，所以本身一致。专家批量回退到 gemv2 时（例如 `Q4D_EXPERT_V3=0` 让深验证回退），如果有专家 plan，`gemv2_expert_batch` 会传 `canon=0` 走旧算术，与 T=1 的专家 kernel 对齐；没有 plan（`Q4D_EXPERT_GEMV=0`）时所有 T 都走 gemv2，用统一算术。
- K-quant 路由专家、XM_HCNORM（gemv2 实际不用）、F32 等不变。
- MTP 的 gemv2（eh / attn / out / 子词表头）自动用统一算术，各 T 之间同样一致；草稿 logits 会有极小变化。

## 适用条件（`gemv2_mma_kind`，主机排块与 kernel 内用同一判定）

- Q8_0：XM_PLAIN、无 mat_ids、`in ∈ {2048, 4096}`、`row_bytes == in/32·34`、权重指针 16B 对齐、qx 8B 对齐 → 深验证全部 attn 投影（qkv_gate、beta_alpha、q/k/v、idx_q/k）和 out 投影。
- Q6_K：`in == 2048`、`row_bytes == 1680`（LM head）。
- 其他 job（同一批量里的 F32 等）在 mma kernel 里按原块划分走 `gemv2_job<T>`（统一算术），所以混合批量照常工作。不满足条件时自动退回 `k_gemv2`。

## 资源占用与模板实例（cuobjdump，sm_120a）

| kernel | REG | STACK | 静态 SMEM |
|---|---|---|---|
| `k_gemv2<1>` | 64（原 54） | 0 | 10496 |
| `k_gemv2<2>` | 64（原 60） | 0 | 10624 |
| `k_gemv2<3..4>` | 64（原 58） | 8–16 | 20864 |
| `k_gemv2<5..13>` | 64 | 16–56 | ≤21248 |
| `k_gemv2_mma<4..8>` | 128 | 0–8 | 25472–25600 |
| `k_gemv2_mma<9..13>` | 128 | 0–8 | 29824–29952 |

（第二版数字。所有 kernel LOCAL = 0，STACK 是小的栈帧/溢出。SMEM：每 warp 1104 B 行窗口 × 8 = 8.8 KB，T ≥ 3 再加 10 KB 激活；每 SM 4 个 CTA 共 ≤ 88 KB，所以驻留数仍由寄存器决定，与旧版相同。）

新增实例：`k_gemv2_mma<T>`，T = 4..13，共 10 个 kernel；每个内含 3 个 mma 主体（Q8_0 KS=4、Q8_0 KS=2、Q6_K）加一份 `gemv2_job<T>` 回退主体。256 线程，`__launch_bounds__(256, 2)` → 每 SM 2 个 CTA（16 warp）。网格：qkv_gate 768 CTA，attn_q 512，out 投影 128，LM head 15520。可被 CUDA graph 捕获，PDL 写法同 `k_gemv2`（job 表与权重在 `griddepcontrol.wait` 前读和预取，qx/y 在之后读写）。

## 预期

- **深验证（T ≥ 5）稠密部分**：每块的 dp4a×T 换成每 16 行×8 列一条 mma，T 增加时计算量几乎不涨，稠密 GEMV 应接近按字节算的带宽下限（约 1.8 GB/次 → 理想约 1.0–1.2 ms）。nsys 里稠密（含 LM head）T=13 现为 3737 µs，**预期降到 1.4–1.9 ms**，每多一行的增量从 ~221 µs 降到 ~20–50 µs；T=5..8 预计省 0.3–1.0 ms。LM head 的 Q6_K 解包较重（每块 4 个字 + 尺度），是最可能达不到下限的部分。
- **浅路径（T ≤ 4，第二版）**：指令数约为旧版的一半，L1 扇区更少，wait 之后的全局延迟次数与旧版相同（第一个窗口在 wait 前已进 SMEM）。预计稠密 Q8_0 **持平或略快**（T=3/4 有望快几个百分点），Q6_K head 大致持平（解包总量与旧版相同）。T=1 寄存器 54 → 64，但驻留 CTA 数不变。主要风险是延迟：T ≥ 3 时激活拷贝多一次 `__syncthreads`；若 T=3/4 不如预期，可以把 `gemv2_xst_blocks` 改成只在 T=4 拷，或用 `-DQ4D_GEMV2_MINB=3` 对比。
- **深验证（第二版）**：mma 路径没动，深验证收益应与第一版实测一致（T=5/8/13：6916 / 8753 / 13562 µs）。
- 输出文本会与当前版本略有不同（每块的舍入位置不同），需要 KL 扫描确认质量。

## 未做 / 风险

1. **专家（`k_expert_gemv_deep`）没有改成 mma**。时间优先给了稠密 + LM head，专家（含共享专家 Q8_0）保持原算术与原 kernel，与 T=1 一致。下一步可以用同样的方法：K-quant 以 32 值子块（Q4_K/Q5_K 每子块一个 6 位尺度/最小值；min 项用激活的 s）求整数点积再乘尺度，并同步改 `dp_expert_v3`、`k_expert_gemv`（T=1）和深验证 kernel。
2. mma 片段布局按 PTX ISA 的 m16n8k32 / m16n8k16 s8 布局写成（A：reg0 = 第 g 行 k 0–15 段，reg1 = 第 g+8 行，reg2/3 = k 16–31 段；C：c0/c1 第 g 行，c2/c3 第 g+8 行）。如果布局理解有误，`Q4D_VERIFY_CHECK` 会直接报不一致（不会悄悄出错）：此时用 `Q4D_MMA=2` 确认统一算术本身一致，再查 mma。
3. mma kernel 128 寄存器、每 SM 16 warp，靠编译器把各叶的读提前；如果是延迟受限，可以试 `-DQ4D_MMA_MINB=3`，或用 `Q4D_MMA_MIN_T=6/7` 调阈值。
4. 第二版的 `ld_words8` 对 Q8_0 只读块内字节；对 Q6_K，超块未 4B 对齐时会读前一超块的末 2 字节（行起点 4B 对齐时总在行内，否则退回 16 位读）。
5. `ld8_a2` 在块未 4B 对齐时会读到块后 2 字节（仍在下一块里；行内最后一块必然 4B 对齐，不会越过张量末尾），前提是权重行 16B 对齐（判定里有检查）。

## 我建议跑的命令

```bash
# 一致性（三种模式都应 PASS）
Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec $M 32 3
Q4D_MMA=2 Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec $M 32 3
Q4D_MMA=0 Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec $M 32 3
# 浅路径速度（与 Q4D_MMA=0 对比）
bench/m4_suite.sh engine/build/q4d_spec A ; Q4D_MMA=0 bench/m4_suite.sh engine/build/q4d_spec A
bench/adapt24.sh
# 深验证收益
bench/agent24.sh /tmp/agentp /tmp/agent_out 1024 && python3 tools/verify_by_t.py /tmp/agent_out/*.log
# 阈值扫描
for t in 4 5 6 8; do Q4D_MMA_MIN_T=$t bench/agent24.sh /tmp/agentp /tmp/agent_out_$t 1024; done
# KL（与改动前 / Q4D_MMA=0 对比）
Q4D_KL_SWEEP=128 Q4D_LLAMA_REF=1 engine/build/q4d_spec $M 128 3 "@/tmp/longp/en_2k.txt"
```
