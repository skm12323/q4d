# 专家 GEMV 搬运流水线提速（P3b，Gemini）

已完成本工作区代码修改与静态审查（未连服务器，未在本机编译或运行；编译、逐位对拍与计时待 RTX 5090 验证）。默认启用新搬运流水线，设 `Q4D_EXPERT_PIPE=0` 可完整回退到改动前的 `k_expert_gemv` 路径做 A/B。

---

## 1. 改动文件

- `engine/src/q4d/gemv.hpp`
  - `ExpertGemvPlan` 新增 `sms`（设备 SM 数）与 `pipe`（是否启用新持久化流水线，默认开，`Q4D_EXPERT_PIPE=0` 关）。
- `engine/src/q4d/gemv.cu`
  - 新增持久化多级 TMA 搬运流水线内核 `k_expert_pipe_up<T, KT>`（gate/up，Q4_K / Q5_K）和 `k_expert_pipe_down<T, KT, FUSED>`（down，Q5_K / Q6_K，含非融合/融合 SwiGLU 模板分离）。
  - 新增辅助组件：`expert_mbar_wait`（带休眠提示的 `mbarrier.try_wait.parity`）、`expert_pipe_compact`（warp 0 ballot 活跃槽压缩）、`expert_pipe_sm_range`（SM 优先均分 tile）、`expert_pipe_issue`（跨专家/共享统一 TMA 发射）、`expert_pack_up_all`、`dp_expert_up_t1`、`dp_expert_up_x1`、`dp_expert_up_x2`、`dp_up_shared_q8`、`dp_expert_down`、`dp_down_shared_q8`、`init_expert_pipe_attrs`（图捕获前一次性配置 opt-in 动态 smem 与 MaxShared carveout）。
  - `make_expert_gemv_plan` 记录 `p.sms` 与 `p.pipe`（gate/up 校验 `same_qx`，down 校验 `sg` 一致性，路由槽上限 96），`launch_expert<T>` 在 `T=1..4` 且 `p.pipe && !p.rl` 时分派新核，否则原样走旧 `k_expert_gemv`。
- `engine/tools/expert_bench.cpp`
  - 将 `capture` 的 A/B 切换改为 `old`（`p.pipe = false`，即改动前默认路径：T=1 用 v2、T=2..4 用 v3）对比 `new`（`p.pipe = plans[l].pipe`），使 T=1..4 均可直接测出相对当前基线的提速与逐位结果。
  - 在 4×4 计时表后追加 `check_umap`：覆盖 4 阶段 × T=2..4、非连续空槽（`-1`）、`nh=1..T` 以及非连续命中行（如 `{0, 2}`）的稀疏 `umap` 逐位与未命中槽/行保护检查。

---

## 2. 设计思路

### 2.1 瓶颈定位（对照现有 `k_expert_gemv` 与 ncu 数据）

1. **两级缓冲 + 极短条带 + `mbarrier` 紧自旋**：旧核每 CTA 仅分 3–4 个小 tile（down Q5_K 仅 5.5 KB/tile），两级缓冲在单 tile 计算远短于 DRAM 延迟时会反复出现取数气泡；8 个 warp 无休眠提示紧自旋轮询 `mbarrier.try_wait.parity` 持续打压 MIO 队列（与 ncu 中 T=3 `MIO Throttle` 一致）。
2. **波次尾波与空槽偏斜**：
   - T=1 gate/up 因 `routed = 16 >= 16` 触发了 `smul = 2`，发射 361 块（170 SM 上 149 个 SM 跑 2 块、21 个 SM 跑 3 块，负载差 1.5×），且 `64/18` 导致 3 vs 4 tile（1.33×）；
   - T=2 验证 32 槽表里约一半 CTA 是 `skip_neg` 空槽（576–608 块白走初始化/`pdl_sync`/退出），且有效块集中在网格前半段；T=3/4 发射 937–1292 块，每个 CTA 仅做 3–4 tile 就退出，反复付序言与冷启动税。
3. **down Q5_K T=3/4 寄存器溢出与写出未合并**：旧核 `ExpertLaneX cache[2][T]` 在 T=3 占 36 寄存器（压进 `__launch_bounds__(256, 4)` 的 64 寄存器上限导致局部内存溢出）、T=4 占 48 寄存器降到 3 块/SM，导致读字节更少的 Q5_K 反而慢于 Q6_K（22.6 vs 22.3、32.2 vs 30.6 µs）；同时每行 `lane==0` 反复从全局读 `y_scale` 并做单线程 4 B 标量写出（T=4 达 27 万次非合并写）。
4. **T=1 未启用 v3 路径**：T=1 仍走 `dp_q45_K`/`dp_q6_K`，每超块多次窄 LDS 且 down 每行重读激活。

### 2.2 新搬运流水线核心结构

- **固定持久化网格（`2 * sms = 340` CTA，每 SM 2 块，`__launch_bounds__(256, 2)`）**：
  - 每次发射恰好 1 个满波（无尾波调度）；每 SM 16 个 warp（4 warp/调度器）足以盖住 ALU 与 LDS 延迟，同时每线程享有 **128 寄存器**，彻底消除 `down Q5_K T=3/4` 寄存器溢出。
  - **活跃槽压缩**：`pdl_sync()` 后由 warp 0 用 `__ballot_sync` + `__popc` 在共享内存里将非负活跃路由槽压缩为 `s_job[]` / `s_mat[]`（`routed <= 96`，最多 3 轮 warp 步），彻底跳过 `skip_neg` 空槽，支持任意非连续 `-1` 分布。
  - **SM 优先均分 tile**：先把全部活跃 tile `[0, total_tiles)` 均分给 `sms` 个 SM（每 SM 差 ≤ 1 tile），再把每个 SM 的区间平分给该 SM 的 2 个 CTA（`sm = blockIdx.x % sms, k = blockIdx.x / sms`）。避免当 `total_tiles` 为偶数时直接按 `2*sms` 切分导致同一 SM 上两块同多/同少（将最坏 SM 偏斜从 ~1.18× 压到 1.02–1.06×），同时让同 SM 两块处理相邻专家行提升 L2 局部性。
  - **跨作业连续 3–4 级 TMA 环**：所有 CTA 在启动时立即由 thread 0 预填 `min(STAGES, count)` 个 TMA 权重块，随后跨专家、跨 `gate`/`up`、跨路由/共享连续流式推进不停顿。`mbarrier.try_wait.parity.acquire.cta.shared::cta.b64` 带 `suspendTimeHint = 0x989680`（10 ms）让等待 warp 休眠，消除 MIO 队列自旋。
  - **条件释放同步**：仅当 `i + STAGES < count`（槽位需要复用）时才做 `fence.proxy.async.shared::cta` + `__syncthreads()`。在 T=1（全阶段 `count = 3..4 <= STAGES = 4`）下，**整层全部权重在 t=0 一次性在途，tile 间零 `__syncthreads()`**。
- **`gate/up`（`k_expert_pipe_up`）**：
  - 路由 `TILE_R = 8`（Q4_K 9.0 KB，Q5_K 11.0 KB），共享 Q8_0 `TILE_S = 4`（8.5 KB，WPR=2），`STAGES = 4`（Q4_K 全 T 与 Q5_K T=1）或 `3`（Q5_K T=2..4）。
  - 所有专家与共享专家复用同一份 `qx`，每 CTA 仅在首批 TMA 在途期间打包一次 `ExpertUpX`；`dp_up_shared_q8` 直接无 bank-conflict 地从 `ExpertUpX` 读取共享激活，并将 WPR=2 归约的 `__syncthreads()` 与 TMA 槽位释放合并（`red[2][T][8]` 双缓冲消除相邻共享 tile 竞争）。
  - **T=1 路由 8 超块进寄存器 `act[8]`**（48 寄存器，零激活 LDS）；**Q4_K T=2..4 配对双 tile 消费 `dp_expert_up_x2`**（一次从 `packed` 读激活算两行，激活 LDS 与同步各减半，仅在无 `umap` 或同 `mat_slot` 时配对，不满足自动退回单 tile `dp_expert_up_x1`）。
  - 保留 T=1 静态共享专家 `pf_shared` 在 `pdl_sync()` 前的 L2 预取（仅由对应 tile 落在共享区的 CTA 预取各自负责的 tile）；1 行 FP32 `gate_inp_sh` 放在负载最轻的 `blockIdx.x == 0` 末尾顺带完成。
- **`down`（`k_expert_pipe_down`）**：
  - T=1 用 `TILE_R = 16 / TILE_S = 8`（`STAGES = 4`，1280 tile 均匀铺满 170 SM 且零 tile 间同步）；T=2..4 用 **`TILE_R = 32 / TILE_S = 16`**（Q5_K 11.0 KB × 4 级、Q6_K 13.1 KB × 3 级，落在 RTX 5090 TMA 8–16 KB 高效区）。
  - 激活 `qx`（每专家仅 0.64–2.56 KB，热在 L2）不再走 TMA 搬运，在首批权重 TMA 在途时由各 lane 直接载入寄存器 `cache[2][T]`；共享 Q8_0 复用同一 `cache[2][T]` 存储 4 块激活（零额外寄存器、非融合路径省去 `x_smem`）。`y_scale` 每专家只读一次进寄存器 `ys[T]`。
  - `dp_expert_down` 一次性预发 `b=0` 与 `b=1` 两个超块的权重 LDS，掩盖共享内存读取延迟；T=2..4 经双缓冲 `out_smem[2][T][32]` 汇集后由前 `nh` 个 warp 各发 1 条 **128 B 整缓存行合并写出**（共享专家 64 B 合并写）。
  - `FUSED`（`Q4D_FUSE=1`）独立模板实例化，保证默认路径不含 `expf` 与额外动态 smem。

### 2.3 共享内存预算（RTX 5090 每 SM 100 KB，确保 2 CTA/SM）

| 内核 | `STAGES` | `TILE_R` | 动态 SMEM | 静态 SMEM | 单 CTA 合计 | 2 CTA/SM 合计（≤102,400 B） |
|---|---:|---:|---:|---:|---:|---:|
| `up Q4_K` T=1..4 | 4 | 8 | 39.4–47.1 KB | ~0.9 KB | 40.2–48.0 KB | 80.4–96.0 KB |
| `up Q5_K` T=1 | 4 | 8 | 47.6 KB | ~0.8 KB | 48.4 KB | 96.8 KB |
| `up Q5_K` T=2..4 | 3 | 8 | 38.9–44.0 KB | ~0.9 KB | 39.8–44.9 KB | 79.6–89.9 KB |
| `down Q5_K` T=1 | 4 | 16 | 22.5 KB | ~0.6 KB | 23.2 KB | 46.3 KB |
| `down Q5_K` T=2..4 | 4 | 32 | 45.1 KB | ~1.6 KB | 46.7 KB | 93.4 KB（融合 98.6 KB） |
| `down Q6_K` T=1 | 4 | 16 | 26.9 KB | ~0.6 KB | 27.5 KB | 55.0 KB |
| `down Q6_K` T=2..4 | 3 | 32 | 40.3 KB | ~1.6 KB | 42.0 KB | 84.0 KB（融合 89.1 KB） |

### 2.4 约束核对

- **逐位一致**：所有路径保持原有 lane 分工、Q4_K/Q5_K/Q6_K/Q8_0 点积表达式与超块累加顺序（`b=0..7` / `0..1` / `0,4,8,12`）、`warp_sum` XOR 蝶形归约、共享 gate/up WPR=2 合并顺序、`__fmul_rn` 路由缩放及 FP32 `gate_inp_sh` 双 warp 归约；`umap` 未命中行和 `skip_neg` 空槽均不写入输出。
- **CUDA Graph / PDL**：无图内主机侧分配或属性设置（`init_expert_pipe_attrs` 仅在 `make_expert_gemv_plan` 中执行一次）；`pdl_sync()` 前仅保留轻量的 `mbarrier.init` 与 T=1 共享专家 L2 预取，不提前占满 SM 计算/DRAM。
- **回退**：`Q4D_EXPERT_PIPE=0` 完整走原 `k_expert_gemv`；`p.rl != nullptr`（融合路由）及 `T > 4` 亦安全回退原路径。

---

## 3. 预计各阶段 T=1..4 的 µs/层（理论估算，待 RTX 5090 实测）

口径与 `expert_bench` 一致（40 层 graph、每层最坏情况 `8T` 个不同活跃专家 + 共享专家；1.6 TB/s 参考下限为权重总字节 ÷ 1.6 TB/s）：

| 阶段 | T | 权重字节/层 | 1.6 TB/s 下限 | 现状 µs/层 | 预计 µs/层 | 预计有效带宽 |
|---|---:|---:|---:|---:|---:|---:|
| gate/up Q4_K | 1 | 11.67 MB | 7.30 µs | 11.9 | **8.2–8.8** | 1.33–1.42 TB/s |
| gate/up Q4_K | 2 | 21.11 MB | 13.19 µs | 19.2 | **14.5–15.6** | 1.35–1.46 TB/s |
| gate/up Q4_K | 3 | 30.55 MB | 19.09 µs | 25.9 | **20.8–22.4** | 1.36–1.47 TB/s |
| gate/up Q4_K | 4 | 39.99 MB | 24.99 µs | 36.5 | **27.5–29.5** | 1.36–1.45 TB/s |
| gate/up Q5_K | 1 | 13.77 MB | 8.61 µs | 12.3 | **9.3–10.0** | 1.38–1.48 TB/s |
| gate/up Q5_K | 2 | 25.30 MB | 15.81 µs | 22.2 | **17.4–18.8** | 1.35–1.45 TB/s |
| gate/up Q5_K | 3 | 36.84 MB | 23.02 µs | 29.9 | **25.0–27.0** | 1.36–1.47 TB/s |
| gate/up Q5_K | 4 | 48.37 MB | 30.23 µs | 39.8 | **32.8–35.2** | 1.37–1.47 TB/s |
| down Q5_K | 1 | 6.88 MB | 4.30 µs | 7.25 | **4.9–5.4** | 1.27–1.40 TB/s |
| down Q5_K | 2 | 12.65 MB | 7.91 µs | 14.2 | **8.9–9.7** | 1.30–1.42 TB/s |
| down Q5_K | 3 | 18.42 MB | 11.51 µs | 22.6 | **13.0–14.2** | 1.30–1.42 TB/s |
| down Q5_K | 4 | 24.18 MB | 15.11 µs | 32.2 | **17.2–18.8** | 1.29–1.41 TB/s |
| down Q6_K | 1 | 8.00 MB | 5.00 µs | 7.73 | **5.6–6.2** | 1.29–1.43 TB/s |
| down Q6_K | 2 | 14.88 MB | 9.30 µs | 15.1 | **10.4–11.4** | 1.31–1.43 TB/s |
| down Q6_K | 3 | 21.76 MB | 13.60 µs | 22.3 | **15.2–16.5** | 1.32–1.43 TB/s |
| down Q6_K | 4 | 28.64 MB | 17.90 µs | 30.6 | **20.0–21.8** | 1.31–1.43 TB/s |

按 40 层折算（端到端实际验证因并集小于 `8T` 且含跳过空槽收益）：
- T=1：gate/up + down 合计预计省 **~200–250 µs/步**；
- T=2..4 验证：预计分别省 **~350 / ~550 / ~850 µs/轮**（真实验证中 T=2 跳过空槽与稀疏 `umap` 还有额外收益）。

---

## 4. 需要在 RTX 5090 上运行的命令

在仓库根目录执行：

```bash
# 1. 编译目标
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j"$(nproc)" --target expert_bench q4d_bench q4d_spec

# 2. 微基准计时 + 逐位对拍（含 umap 稀疏命中检查）
engine/build/expert_bench
Q4D_NO_PDL=1 engine/build/expert_bench
Q4D_FUSE=1 engine/build/expert_bench
Q4D_EXPERT_V3=0 engine/build/expert_bench   # 额外对照纯 v2 逐位一致
Q4D_EXPERT_PIPE=0 engine/build/expert_bench # 验证回退开关

# 3. T=1 端到端生成文本逐字节对拍与速度 A/B
export M="${M:-$HOME/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
Q4D_EXPERT_PIPE=0 engine/build/q4d_bench "$M" 256 > /tmp/pipe-old-t1.txt
Q4D_EXPERT_PIPE=1 engine/build/q4d_bench "$M" 256 > /tmp/pipe-new-t1.txt
python3 - <<'PY'
from pathlib import Path
a = Path("/tmp/pipe-old-t1.txt").read_bytes().rsplit(b"\n----\n", 1)
b = Path("/tmp/pipe-new-t1.txt").read_bytes().rsplit(b"\n----\n", 1)
assert len(a) == len(b) == 2 and a[0] == b[0], "T=1 text mismatch"
print("T=1 text PASS")
PY
tail -n 1 /tmp/pipe-old-t1.txt /tmp/pipe-new-t1.txt

# 4. M4 回归套件（验证 GPU == GREEDY、SPEC == GREEDY 及验证/草稿耗时）
Q4D_EXPERT_PIPE=0 bash bench/m4_suite.sh engine/build/q4d_spec "A 1 2 3"
Q4D_EXPERT_PIPE=1 bash bench/m4_suite.sh engine/build/q4d_spec "A 1 2 3"

# 5. 24 条提示自适应深度 A/B
Q4D_EXPERT_PIPE=0 bash bench/adapt24.sh 3 engine/build/q4d_spec
Q4D_EXPERT_PIPE=1 bash bench/adapt24.sh 3 engine/build/q4d_spec

# 6. 可选：nsys 分项剖析（对比 k_expert_gemv vs k_expert_pipe_*）
Q4D_EXPERT_PIPE=0 bash bench/nsys_verify.sh 2 /tmp/expert-pipe-old 'k_expert_'
Q4D_EXPERT_PIPE=1 bash bench/nsys_verify.sh 2 /tmp/expert-pipe-new 'k_expert_'
```
