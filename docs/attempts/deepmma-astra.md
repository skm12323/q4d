已在 `attempt/deepmma-astra` worktree 完成。默认启用 `Q4D_MMA=1`，`Q4D_MMA=0` 回退到原算术、kernel 和网格。未连接服务器，未编译或运行 GPU 测试。`git diff --check` 已通过，逐位一致性、KL 和浅路径速度待 RTX 5090 验证。

### 改动与设计

| 路径 | 1–4 行 | 5–13 行 |
|---|---|---|
| 稠密 Q8_0、共享专家 Q8_0 | dp4a 后做块内整数归约 | 每 32 值一次 `m16n8k32` |
| 路由专家 Q4_K / Q5_K | 按命中行走 dp4a | 命中 ≥5 行走 `m16n8k32`，每个子块单独做 scale 和 min 修正 |
| LM head、专家 Q6_K | 分别求两个 16 值整数点积 | 每 32 值做两次 `m16n8k16`，分别应用两个有符号 scale |

每个 mma tile 覆盖 16 个输出行和 8 个 token。第 9–13 个 token 使用第二组 B fragment，复用同一组权重 A。专家先按 `umap` 压紧命中行，再按原 token 行号写回。即使窗口为 T=13，只命中一行的专家也走单行算术。

**逐位一致性的设计依据**是所有量化路径按 `块号 % 8` 使用八条固定的 FP32 累加链。dp4a 和 mma 先给出相同的精确整数点积，再调用同一个缩放函数，最后用相同的加法树合并。解码、浅验证、深验证及复用 GEMV 的 MTP 都经过这套算术。发射沿用 `q4d_launch` 和现有 PDL 等待顺序，无新增设备工作区。

改动位于 [gemv_block_dot.cuh](C:/Users/lenovo/Qwen-attempts/deepmma-astra/engine/src/q4d/gemv_block_dot.cuh)、[expert_block_dot.cuh](C:/Users/lenovo/Qwen-attempts/deepmma-astra/engine/src/q4d/expert_block_dot.cuh)、[gemv.cu](C:/Users/lenovo/Qwen-attempts/deepmma-astra/engine/src/q4d/gemv.cu) 和 [gemv.hpp](C:/Users/lenovo/Qwen-attempts/deepmma-astra/engine/src/q4d/gemv.hpp)。[gemv2_bench.cu](C:/Users/lenovo/Qwen-attempts/deepmma-astra/engine/microbench/gemv2_bench.cu) 新增 `GEMV2_DEEP=1`，覆盖 T=1..13，并检查非连续命中行在 4→5、8→9 两个边界的写回结果和未命中槽。

### 资源与预期

- **新增 16 个 global kernel 模板实例**，稠密 6 个，专家 10 个。深路径每线程持有 4 或 8 个 FP32 输出累加器。实际寄存器数和 spill 需要查看编译产物。
- **深稠密**每 CTA 使用 4 KiB 归约缓冲，加上 job 前缀和 HC scale，源码显式静态共享内存最多 4,816 B。**深专家**复用动态共享内存，gate/up 最多 32 KiB，down 最多 16,000 B。
- **性能预期**是 T≥8 的稠密和高命中专家每增加一行的耗时下降。Q6_K 每块需要两次 mma，低命中专家仍花时间搬权重。浅路径保留专家权重流水，一 warp 一输出行时，每 lane 连做两次 dp4a 再归约，以压低额外开销。**T≤4 是否持平仍需 A/B，尤其是 T=1 的 Q6_K head。**

### RTX 5090 上运行

以下命令假设已设置模型路径 `M`。两种模式使用独立进程和日志目录。

```bash
set -euo pipefail
export M
BIN=engine/build/q4d_spec

cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j"$(nproc)" --target q4d_spec gemv2_bench

# 查看实际寄存器、栈和静态共享内存
cuobjdump --dump-resource-usage "$BIN" | c++filt |
  grep -A2 -E 'k_(gemv2_block|expert_block)'

# 先验收全 T 的 hidden、logits 和 token 逐位一致性
for mma in 0 1; do
  Q4D_MMA=$mma Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 "$BIN" "$M" 32 3
done

# 限制 lookup 深度，使浅路径 A/B 只覆盖 T≤4
for mma in 0 1; do
  Q4D_MMA=$mma Q4D_LOOKUP_D=3 bench/m4_suite.sh "$BIN" A
  Q4D_MMA=$mma Q4D_LOOKUP_D=3 bench/adapt24.sh
done

# 深验证按 T 比较，并保留两套 KL 输出
for mma in 0 1; do
  out="/tmp/agent_out_mma${mma}"
  Q4D_MMA=$mma Q4D_LOOKUP_D=12 bench/agent24.sh /tmp/agentp "$out" 1024
  python3 tools/verify_by_t.py "$out"/*.log

  Q4D_MMA=$mma Q4D_KL_SWEEP=128 Q4D_LLAMA_REF=1 \
    "$BIN" "$M" 128 3 "@/tmp/longp/en_2k.txt" | tee "/tmp/kl_mma${mma}.log"
done
```

要单独定位专家阈值或第二组 B fragment，可用含对应张量的 GGUF shard 跑微基准：

```bash
for c in gate_up_union down_union; do
  GEMV2_DEEP=1 Q4D_MMA=1 engine/build/gemv2_bench "$M" 5 "$c"
done
```