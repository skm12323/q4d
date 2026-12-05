# 任务：GDN 与 QSA 的多行批处理和单步优化（M4 P1）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、我要跑的命令。

## 先读
- `docs/ROADMAP-M4.md`、`docs/M4-PROGRESS.md`、`docs/proposals/ROADMAP-2026-12-06-claude.md`（无 PDL 剖析）、`docs/attempts/roadmap-sol.md` §2（GDN/QSA 部分）、
  `docs/MODEL-SEMANTICS.md`（GDN、QSA、索引器语义）。
- 代码：`engine/src/q4d/kernels.cu`（`k_gdn_pre`、`k_gdn_recur`、`k_gdn_recur_rows`、`k_gdn_out_norm`、`k_qsa_prep`、`k_qsa_attn`），`engine/src/q4d/qsa_idx.cu`
  （`k_idx_prep/score/select`），`decode.cpp::layer`（T=1），`decode_verify.cpp::verify_forward`（T 行：GDN pre 按行发射、recur 多行、out_norm 多行；
  QSA 五个 kernel 按行串行发射），`spec_loop.cpp`（GPU 常驻循环：接受后 `select_copy` 把快照槽 a 拷回当前 GDN 状态 / conv 历史 / PLE 历史）。

## 现状（无 PDL，每个 kernel 串行）
- T=1：GDN recur 30×7.9 + pre 30×1.8 + out_norm 30×1.5 ≈ 335 µs（状态 30 层 × 2 MB，读写下限 ~75 µs）；QSA attn 10×19.2 + indexer 30×1.9 + prep 10×1.9 ≈ 269 µs。
- 验证 T=3：GDN recur 357 + pre 137（按行 3 次发射）；QSA attn 320 + indexer 154 + prep 48（按行串行）。
- 提交（GPU 循环内）57 µs/轮：拷 30 层 S（2 MB）+ conv 历史 + PLE 历史。

## 要求
1. **GDN 批 pre**：T 行的 `gdn_pre`（因果卷积 + beta/g）一个 kernel 完成，卷积历史在块内按行推进，写各行的 conv 快照槽。
2. **GDN 单步/多行持久化**：`pre + recur + out_norm`（每层）合成一个 kernel 的实验版本（T=1 与 T 行）；状态原地或按槽写出，结果逐位相同。
3. **提交免拷贝（可选，若改动可控）**：GDN/conv/PLE 状态用设备端指针表（或槽索引）间接寻址，接受后只切换"当前槽"，不再 `select_copy`；
   注意下一窗口不能覆盖仍在读的槽；T=1 路径与主机路径（`commit()`）同步维护。
4. **QSA T 行批处理**：`idx_prep/score/select/qsa_prep/qsa_attn` 按 T 行一次发射；第 r 行能看到本窗口前 r 行写入的 K/V 与 raw key、
   池化块凑满时的 pooled key；每行独立打分 / 选块 / 因果遮罩，保留现有并列规则与归约顺序 → 每行与 T=1 逐位相同。短上下文（≤2051 cell 全选）可走快路径。
5. 全部用 `q4d_launch` + `pdl_sync()`、可被 CUDA graph 捕获；T=1 路径不能变慢（用模板实例隔离）。
6. 每项给出预期节省的 µs。

## 验证（我来跑）
`q4d_bench`（T=1 输出文本与改动前逐字节相同）、`q4d_spec`（`SPEC == GREEDY`、`GPU == GREEDY`，d1–d3）、`Q4D_SPEC_LOG` 的各阶段时间。
