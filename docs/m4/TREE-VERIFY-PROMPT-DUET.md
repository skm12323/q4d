请阅读 GitHub 私有仓库 skm12323/Qwen（main 分支）里的 `docs/m4/TREE-VERIFY-TASK.md`，按其中的要求完成 #2 树形验证任务。

补充说明：
- 你无法访问 GPU 服务器，只写代码和文档；编译、逐位对拍、计时由维护者在 RTX 5090 上完成。
- 请在新分支 `attempt/treeverify-duet` 上工作，完成后开 PR 指向 main（不要合并），PR 描述里写清：每个阶段完成到哪里、设计要点、预期收益、维护者需要运行的命令、未完成的部分和风险。
- 先完成阶段 0（只统计、不改输出的收益测量开关），给出运行命令；阶段 1–3 可以继续推进，但每个阶段结束时都要保证能编译、且开关未设置时行为与速度完全不变。
- 最高约束是逐位一致：验证的每一行与提交后的全部状态必须与逐 token 单步解码完全相同，不允许任何改变数值的捷径。
- 背景资料：`docs/TODO.md`（优化表与历史）、`engine/src/q4d/` 下的 `decode_verify.cpp`、`spec_loop.cpp`、`mtp.cpp`、`kernels.cu`、`gemv.cu`、`qsa_idx.cu`，以及 `docs/m4/` 下其他 `*-TASK.md`（之前任务的写法与约束）。
