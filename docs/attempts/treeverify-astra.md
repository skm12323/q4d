## 完成情况

已在 `attempt/treeverify-astra` 分支的工作树上完成**阶段 0 的代码与文档**，共改动 9 个文件。未连接服务器，未编译或运行 GPU 测试。

Git 索引位于沙箱外，`git add` 的提权申请被拒绝，尚未提交。已另存完整补丁，并验证可以应用到当前基线 `4764630`。

- [完整补丁](C:/Users/lenovo/AppData/Local/Temp/treeverify-astra-stage0-cehldy2v.patch)
- [阶段 0 设计与运行说明](docs/m4/TREE-SIM.md)

| 阶段 | 状态 |
|---|---|
| 0 · 理论收益统计 | 代码完成，等待 5090 实测 |
| 1 · 树形设计文档 | 等待收益门槛判定 |
| 2 · 树形验证实现 | 未开始 |
| 3 · 树形逐位对拍 | 未开始 |

按照要求，在取得阶段 0 实测结果之前，不提前推进后续阶段。

## 改动与设计

新增默认关闭的 `Q4D_TREE_SIM=1`。

- **GPU 统计**：独立读取 MTP logits，记录第二、第三候选，覆盖普通起草和合并追赶路径。
- **逐轮记录**：记录有效深度、首拒位置、真 token、候选 ID、命中情况和理论额外接受数。
- **收益模拟**：保留主链，首位置增加一个第二候选叶子。命中计 `+1`，查找轮、末轮、超出 13 行的窗口不计收益。
- **基准汇总**：扩展 `adapt24.sh`、`agent24.sh`，新增 `bench/tree_sim.py`，按六类负载分别汇总，并检查两项贪心一致性。

原有 argmax、概率、验证、接受和提交逻辑均未修改。关闭统计时不增加 CUDA graph 节点或设备缓冲。开启后复用现有同步点。

深度 5、生成 1024 token 时，新增设备缓冲 **24,640 B**，已计入显存回退判断。

## 维护者运行命令

在服务器项目根目录执行。

```bash
export M="$HOME/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

cmake --build engine/build --target q4d_spec -j

cuobjdump --dump-resource-usage engine/build/q4d_spec \
  | grep -A3 'k_tree_sim_'
```

检查两个新 kernel 的 `STACK ≤ 8 B`。

**原有逐位对拍**

```bash
Q4D_VERIFY_CHECK=1 engine/build/q4d_spec \
  "$M" 64 5 @/tmp/agentp/agent_edit_0.txt
```

**阶段 0 六类负载统计**

```bash
Q4D_TREE_SIM=1 bash bench/adapt24.sh 5

Q4D_TREE_SIM=1 DEPTH=5 bash bench/agent24.sh \
  /tmp/agentp /tmp/agent_tree_sim 1024
```

两套脚本各跑一次即可。

## 收益判定

设实际输出 token 总数为 N，总轮数为 C，额外命中总数为 E。

| 指标 | 计算方式 |
|---|---|
| 当前 tokens/cycle | N / C |
| 理论树形 tokens/cycle | (N + E) / C |
| 理论收益 | E / N |

脚本会自动标记 `STOP` 或 `>=3%`。

项目原先预计散文 / 中文提升 6–10%，智能体提升 2–4%，目前仍是待验证的预期。首层模拟没有扣除新增验证行和状态分叉的成本，不能直接当作吞吐提升。

## 已检查与剩余风险

- 通过 `git diff --check`、两个 Bash 脚本语法检查。
- 通过合成日志测试，覆盖 3% 边界、缺失记录、重复运行及贪心不一致。
- 通过补丁正向和反向应用检查。
- CUDA 编译、graph 捕获、寄存器溢出、逐位一致性及实际收益均待 5090 验证。

**下一步需要六类统计汇总。** 重点看 prose、zh 的理论收益。若低于 3%，按约定停在阶段 0；达到门槛后再推进树形设计、实现和逐位对拍。