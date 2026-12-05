已在 `attempt/moe-fusion-sol` worktree 完成。默认路径下，T=1 decode 和 MTP 每层少 **2 个 kernel**，verify 每层少 **1 个 kernel**。`git diff --check` 通过。未连接服务器，CUDA 编译、逐位验证和计时留在 RTX 5090 上运行。

### 设计与改动文件

- [kernel_ops.cuh](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/kernel_ops.cuh)、[kernels.cu](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/kernels.cu) 共用原有 softmax、top-8、SiLU 和 q8_1 运算。路由保留 256 线程块、归约顺序和同分时取较小专家号的规则。
- [gemv.cu](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/gemv.cu)、[gemv.hpp](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/gemv.hpp) 在 PDL wait 后由各路由 CTA 重算 top-8。CTA 0 写出 `ids/rw`，下游 wait 保证可见。Down 在搬运权重时逐 warp 计算 SwiGLU 并量化到共享内存，覆盖 Q5_K 路由专家和 Q8_0 共享专家。
- [decode.cpp](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/decode.cpp)、[decode.hpp](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/decode.hpp)、[decode_verify.cpp](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/decode_verify.cpp)、[mtp.cpp](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/mtp.cpp)、[mtp.hpp](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/src/q4d/mtp.hpp) 接入融合。Verify 继续先做多行路由与专家并集。`Q4D_EXPERT_GEMV=0` 走独立路由、SwiGLU 和旧 GEMV。
- [gemv2_bench.cu](C:/Users/lenovo/Qwen-attempts/moe-fusion-sol/engine/microbench/gemv2_bench.cu) 增加融合与独立路径的逐位对比，覆盖路由并列分数、权重、共享专家、并集空槽及 T=1–4 的输入列距。

按约 3 µs 一次依赖交接估算，T=1 和 MTP 每层少约 6 µs 的交接开销，verify 少约 3 µs。计入各 CTA 重算后的净收益，预期分别约 **3–6 µs/层**和 **1–3 µs/层**，以 5090 实测为准。

### 5090 验证命令

```bash
set -euo pipefail
MODEL=/path/to/shard1.gguf
LLAMA_DIR="$HOME/src/llama.cpp"
B=engine/build-moe-fusion
BASE=../moe-fusion-before

git worktree add --detach "$BASE" f55b7dd
cmake -S "$BASE/engine" -B "$BASE/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$LLAMA_DIR"
cmake --build "$BASE/build" --target q4d_bench -j

cmake -S engine -B "$B" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$LLAMA_DIR"
cmake --build "$B" --target q4d_bench q4d_spec gemv2_bench -j

"$BASE/build/q4d_bench" "$MODEL" 256 > before.log
"$B/q4d_bench" "$MODEL" 256 > fused.log
Q4D_EXPERT_GEMV=0 "$B/q4d_bench" "$MODEL" 256 > fallback.log
cmp <(sed '$d' before.log) <(sed '$d' fused.log)
cmp <(sed '$d' before.log) <(sed '$d' fallback.log)
tail -n 1 before.log fused.log fallback.log

for d in 1 2 3; do
    "$B/q4d_spec" "$MODEL" 256 "$d" | tee "spec-d${d}.log"
    grep -F 'SPEC == GREEDY' "spec-d${d}.log"
    grep -F 'GPU == GREEDY' "spec-d${d}.log"
done

for c in gate_up down down_union; do
    "$B/gemv2_bench" "$MODEL" 20 "$c"
done
```

`cmp` 比较去掉末尾测速行后的输出字节。微基准应报告 `fused router T=1 bits OK`，以及 `down` 和 `down_union` 各自的四行 `fused swiglu ... bits OK`。