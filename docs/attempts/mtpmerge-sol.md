已在 `attempt/mtpmerge-sol` 实现 P3a ③，默认开启。`Q4D_MTP_MERGE=0` 恢复原 GPU 循环，主机投机路径和 `Q4D_NO_GPULOOP` 保持原行为。

- **GPU 循环**在 WHILE 前计算首轮草稿第 0 步。此后每轮验证并执行 `spec_accept`，再按设备上的 `a` 选择一个 `R=a+1` 的子图。子图先读取本轮已接受的草稿，再由最后一行写出下一轮的 `draft[0]`、`probs[0]` 和链式残差。循环从第 1 步续跑，退出时只追赶已接受行。 [spec_loop.cpp](C:/Users/lenovo/Qwen-attempts/mtpmerge-sol/engine/src/q4d/spec_loop.cpp:127)
- **MTP 多行前向**复用多行 HC、GEMV2、QSA 和按 `R` 构建的 MoE 并集表。索引器按每行的位置限制可见池和 cell，跨池边界时用经过 FP16 舍入的本批键池化。最后一行复用原来的单行词表头与 `argmax_prob`。静态核对未发现需要改变单行归约顺序的算子，逐位一致性仍需在 5090 上确认。 [mtp.cpp](C:/Users/lenovo/Qwen-attempts/mtpmerge-sol/engine/src/q4d/mtp.cpp:304)
- **日志**保留本轮概率，再允许合并子图覆盖首步概率。合并开启时，`catchup_us` 包含下一轮的第 0 步，A/B 应逐轮比较 `draft_us + catchup_us`。套件可保留逐轮日志，`tok/cyc` 取自 GPU 循环。 [m4_suite.sh](C:/Users/lenovo/Qwen-attempts/mtpmerge-sol/bench/m4_suite.sh:4)

按每多一行 **40–60 µs** 估算，代码类每轮省 **110–146 µs**，约 **+2.3%**。散文每轮省 **61–81 µs**，约 **+1.4%**。实际收益取决于专家重合度和长上下文的 QSA 成本。

本地通过了补丁空白检查、Bash 语法检查，以及位置和缓冲区边界的静态核对。未连接服务器，未编译或运行 CUDA。

**5090 验证命令**

```bash
cmake --build engine/build --target q4d_spec -j

ab=$(mktemp -d)
for merge in 0 1; do
  Q4D_MTP_MERGE=$merge Q4D_SUITE_LOG_DIR="$ab/$merge" \
    bench/m4_suite.sh engine/build/q4d_spec A
done

# 空 diff 表示两版每轮接受数 a 一致。套件同时报告 GPU == GREEDY。
for p in code prose zh; do
  test -s "$ab/0/A-$p.log" && test -s "$ab/1/A-$p.log" || exit 1
  diff -u <(awk '$11=="a" {print $1, $12}' "$ab/0/A-$p.log") \
          <(awk '$11=="a" {print $1, $12}' "$ab/1/A-$p.log") || exit 1
done

for merge in 0 1; do
  Q4D_MTP_MERGE=$merge bench/adapt24.sh
  Q4D_MTP_MERGE=$merge bench/long_ctx.sh /tmp/longp
done
```