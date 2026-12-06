已在 worktree `attempt/hcsplit-astra` 完成。全程本地编辑，未连接服务器、编译或运行 GPU 测试。`kernels.cu` 无改动。

**改动与设计**

- [gemv.cu](./engine/src/q4d/gemv.cu) 的新 kernel 每个 CTA 处理同一路的两个输出行。每行用 136 次 16 B `cp.async` 搬入连续的 2176 B 权重。搬运在 `pdl_sync()` 前发出，激活 `x` 在同步后读取。
- T=1 使用独立模板实例。T=2、3、4 时，每个 token 有自己的一对 warp，并行消费同一份共享权重。每个 lane 仍按 `part, part+2, …` 累加，随后调用原 `warp_sum`，最后以 `偶块部分和 + 奇块部分和` 写出。原标量 kernel 保留作对拍基准和未对齐权重的回退路径。
- [hc_split_bench.cpp](./engine/tools/hc_split_bench.cpp) 已接入 [CMake](./engine/CMakeLists.txt)。每张 graph 连续发射 81 次，使用 80 份 `260×8192` 和一份 `256×8192` 的独立随机 Q8_0 权重。对 T=1..4 分别报告新旧平均 µs，逐位 `memcmp` 全部有效输出，并检查输出行距内的填充区。失败返回非零。

**预期时间**：按 `M4-HEADROOM.md` 对 P2a-C 的节省量折算，T=1 约 **2.7 µs/次**，T=3 约 **3.8 µs/次**。这是预算估计。验收目标 2.5 / 3.5 µs 对应 nsys 中 81 次 `HC split` 合计不超过 **202.5 / 283.5 µs**。本地静态检查已核对搬运覆盖、lane 索引顺序、输出唯一写入和旧 kernel 函数体；逐位结果和耗时待 5090 验证。

**5090 上从仓库根目录运行**

```bash
set -euo pipefail
unset Q4D_HC_ROWS Q4D_NO_PDL
export M="${M:-$HOME/models/mtp-ft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
D=$(mktemp -d)

cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j --target hc_split_bench q4d_bench q4d_spec

# 第一遍对齐 HEADROOM 的无 PDL 口径，第二遍验证默认 PDL 捕图路径
Q4D_NO_PDL=1 flock ~/gpu.lock engine/build/hc_split_bench
flock ~/gpu.lock engine/build/hc_split_bench
```

```bash
# T=1 原版与新版使用相同模型和默认 prompt，只去掉最后一行测速统计
git worktree add --detach "$D/base" 3e446eb
cmake -S "$D/base/engine" -B "$D/old-build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/old-build" -j --target q4d_bench
flock ~/gpu.lock "$D/old-build/q4d_bench" "$M" 256 > "$D/old.out"
flock ~/gpu.lock engine/build/q4d_bench "$M" 256 > "$D/new.out"
cmp <(sed '$d' "$D/old.out") <(sed '$d' "$D/new.out")

# 九组均须同时出现两个一致性标记
bench/m4_suite.sh engine/build/q4d_spec "1 2 3" | tee "$D/suite.log"
awk '/GPU == GREEDY/ && /SPEC == GREEDY/ {ok++} END {exit !(NR == 9 && ok == 9)}' "$D/suite.log"

# d=2 的剖析包含 T=1 解码和 T=3 验证
bench/nsys_verify.sh 2 "$D/hc-d2" hc_split
python3 tools/nsys_graph_breakdown.py "$D/hc-d2.sqlite"
```