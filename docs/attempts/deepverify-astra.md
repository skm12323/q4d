已在 `attempt/deepverify-astra` worktree 完成。**查找草稿默认最多 12 个，按实际长度 `L` 选择 `T=L+1` 验证，最大 T=13。MTP 自适应起草仍最多 3 步。** `Q4D_LOOKUP=0` 和 `Q4D_LOOKUP_D=3` 都保留原有浅验证配置。

### 改动与设计

- **浅验证保留五槽环和四行专家布局。** 旧设计把环从 5 槽改为 7 槽时，默认非融合 SwiGLU 在每层处理的专家位置会从 `33×4` 增至 `49×6`，即使实际 T 仍是 4。这个变化可能解释部分 150 µs 回退。现在深验证使用 14 槽，浅验证仍按 5 槽写入，提交按本轮实际 T 选择正确的快照。
- **深验证按算子分块。** GDN、PLE 和索引器处理完整窗口。稠密 GEMV 每批最多 8 行，QSA attention 每批最多 6 行，沿用 T=1 的归约顺序。路由和专家每批最多 4 行，复用原有 v3、并集表和任务数上限。另修正了单行 MoE 汇总读取并集映射的问题，覆盖 T=5、9、13 的单行末块。
- **MTP 完整追赶。** 所有接受位置都补写 KV，每批最多 4 行。前面的块写完缓存即结束，最后一块计算下一轮首个草稿。深验证和深追赶各有一个外层 IF，浅轮次只需跳过这个入口。
- **测量与对拍。** `Q4D_SPEC_LOG` 新增实际 `T`。`tools/verify_by_t.py` 跳过预热，报告各 T 的样本数、中位 `verify_us` 和相邻 T 的差值。`Q4D_VERIFY_CHECK=1` 逐位比较 T=1..13 每行的 logits 和隐藏状态，并遍历所有接受前缀，检查部分提交后的下一次验证。

### 开销与预期

DL=12 相对四行配置预计新增约 **587 MiB 显存**，其中约 568 MiB 是 GDN／PLE 快照，约 14 MiB 是行缓冲，约 4.5 MiB 是任务表。CUDA graph 实例的驱动开销需实测。新增 **7 个 CUDA kernel 模板实例**，均用于 GDN／PLE，另有一个非模板条件选择 kernel。

预期收益主要来自高命中提示每轮提交更多 token。跨过 4、6、8 行的分块边界时，边际耗时可能跳升，不能直接把浅路径的 0.81 ms/行外推到 T=13。本地已通过 `git diff --check`、槽位和条件分支穷举检查，以及日志汇总样例检查。按要求未连服务器、未编译或运行 GPU 对拍，**浅路径零回退、逐位一致和实际吞吐增益均待 5090 验证**。

### RTX 5090 上运行

```bash
export M="${M:-$HOME/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"

cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build --target q4d_spec -j

# T=1..13 逐位对拍，包括部分拒绝、深提交后再走浅验证
Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec "$M" 32 3

# 原路径，以及启用深图后 T≤4 的回归比较
Q4D_LOOKUP=0 bench/m4_suite.sh engine/build/q4d_spec A
Q4D_LOOKUP_D=3 Q4D_SUITE_LOG_DIR=/tmp/m4-d3 bench/m4_suite.sh engine/build/q4d_spec A
Q4D_SUITE_LOG_DIR=/tmp/m4-d12 bench/m4_suite.sh engine/build/q4d_spec A
python3 tools/verify_by_t.py /tmp/m4-d3/*.log
python3 tools/verify_by_t.py /tmp/m4-d12/*.log

# 同一组智能体提示比较 DL=3 和默认 DL=12
Q4D_LOOKUP_D=3 bench/agent24.sh /tmp/agentp /tmp/agent_out_d3 1024
bench/agent24.sh /tmp/agentp /tmp/agent_out 1024
python3 tools/verify_by_t.py /tmp/agent_out/*.log

bench/adapt24.sh
```