已在 `attempt/gdndeep-astra` worktree 完成。默认 `NS=8`、`T=5..13` 时启用新路径，`Q4D_GDN_DEEP_OLD=1` 可回退。T≤4 继续使用原 kernel 和五槽环。全程未连接服务器，未编译或运行 CUDA；**550 µs / 750 µs 两项目标仍待 5090 实测**。

### 成本与预期收益

以下是 30 层合计的 **S 快照逻辑写入量**。按有效带宽 1.2–1.6 TB/s 折算，单这一项就值得改。

| T | 原写入 | 新写入 | 写流量差折算 | 达标所需净节省 |
|---:|---:|---:|---:|---:|
| 8 | 480 MiB | 217.6 MiB | 172–229 µs | 205 µs |
| 13 | 780 MiB | 307.8 MiB | 309–413 µs | 约 400 µs |

原 kernel 每行每层执行 65,536 次 Q/K 通道卷积，唯一通道只有 4,096 个。新路径把卷积和归一化各做一次，输出侧 DSM 读取也从 32,768 个 FP32 降到 4,096 个。递推本身每个 S 元素仍执行一次乘法和三次 FMA。实际净收益取决于这些节省能否覆盖每层新增的一次预处理发射，以及预处理结果的写回和读取。

### 实现与逐位一致性

- **深窗预处理与输出。** 按窗口行和 head 并行计算卷积。窗口开头缺少的历史从当前槽读取，其余直接取前面的输入行。递推后，每个 `(行, value head)` 由一个 CTA 汇集 128 个输出，保留原 warp 蝶形和四个部分和的累加顺序。每个 cluster 的屏障从 `T+1` 次降到 2 次。[kernels.cu](C:/Users/lenovo/Qwen-attempts/gdndeep-astra/engine/src/q4d/kernels.cu:1196)
- **快照与提交。** 按零基行号，`0、4、8、12` 和窗口末行写完整 S。其余行在原槽内按 tile 保存 FP32 的 `k`、每个 lane 实际算出的 `d` 和 `decay`。任意前缀最多重放三行，每个元素逐行执行 `fmaf(k, d, __fmul_rn(S, decay))`。卷积历史仍逐行完整写入。主机提交和 GPU graph 共用重放 kernel，无新增设备缓冲或生产路径 host 同步。GPU 重放计入 `commit_us`；发生重放时，30 层合计另读 60 MiB 检查点、写 60 MiB 最终状态，并读取更新记录。[提交 kernel](C:/Users/lenovo/Qwen-attempts/gdndeep-astra/engine/src/q4d/kernels.cu:1327) · [主机提交](C:/Users/lenovo/Qwen-attempts/gdndeep-astra/engine/src/q4d/decode_verify.cpp:332) · [GPU graph 提交](C:/Users/lenovo/Qwen-attempts/gdndeep-astra/engine/src/q4d/spec_loop.cpp:269)
- **资源。** 新增三个非模板 kernel，没有新增 `MultiRow/NS/Slots` 特化。主 kernel 仍是 8 CTA/cluster、128 线程/CTA，每线程持有 16 个 S 元素。按源码数组计算，主 kernel 静态 SMEM 从 1,784 B 增至 15,112 B/CTA；预处理用 16 B，重放用 256 线程/CTA，每线程持有 8 个 S 元素。实际寄存器数及 spill 要看编译结果。
- **验证覆盖。** `Q4D_VERIFY_CHECK=1` 现会对所有 91 个 `(T,a)` 组合直接逐字节比较 30 层已提交的 S 和卷积历史，并单测从槽 13 跨到槽 0 的三行重放。本地 `git diff --check` 通过，静态枚举核对了 1,134 个深环起点、窗口和前缀组合，以及每个 tile 的全部 2,048 个元素映射。[q4d_spec.cpp](C:/Users/lenovo/Qwen-attempts/gdndeep-astra/engine/tools/q4d_spec.cpp:57)

### 5090 上运行

从仓库根目录执行，`M` 指向模型首个 GGUF 分片。

```bash
set -euo pipefail
export M
bin=engine/build/q4d_spec
args=("$M" 64 5 @/tmp/agentp/agent_edit_0.txt)
unset Q4D_GDN_CL Q4D_GDN_FUSED Q4D_GDN_DEEP_OLD Q4D_NO_PDL Q4D_VB_ONLY Q4D_VERIFY_BENCH

cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build --target q4d_spec -j
cuobjdump --dump-resource-usage "$bin" | grep -A2 -E 'Function .*k_gdn_(deep_pre|fused_cl_deep|deep_commit)'

Q4D_VERIFY_CHECK=1 "$bin" "${args[@]}"

for old in 1 0; do
  Q4D_GDN_DEEP_OLD=$old Q4D_VERIFY_BENCH=40 "$bin" "${args[@]}" |
    tee "/tmp/gdn-bench-old${old}.txt"
done
```

无 PDL 的 nsys 比较取每次验证的 **GDN 合计**。新版要把 `k_gdn_deep_pre` 和 `k_gdn_fused_cl_deep` 都计入，仓库的分类脚本会自动相加。

```bash
for t in 8 13; do
  for old in 1 0; do
    out="/tmp/gdn-t${t}-old${old}"
    Q4D_NO_PDL=1 Q4D_GDN_DEEP_OLD=$old Q4D_VB_ONLY=$t Q4D_VERIFY_BENCH=10 \
      nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \
      --force-overwrite=true --export=sqlite -o "$out" "$bin" "${args[@]}"
    python3 tools/nsys_graph_breakdown.py "$out.sqlite"
  done
done
```

端到端 A/B 用独立输出目录保留日志。最后一条按实际 `T,a` 汇总，可以看出固定窗节省了多少，以及提交重放花回了多少。

```bash
for old in 1 0; do
  out="/tmp/agent_out-gdn-old${old}"
  Q4D_GDN_DEEP_OLD=$old bash bench/agent24.sh /tmp/agentp "$out" 1024
  Q4D_GDN_DEEP_OLD=$old bash bench/adapt24.sh
  awk '$11=="T" && $12>4 {
         k=$12" "$14; n[k]++; v[k]+=$6; c[k]+=$8
       } END {
         for (k in n) print k, n[k], v[k]/n[k], c[k]/n[k], (v[k]+c[k])/n[k]
       }' "$out"/*.log | sort -n -k1,1 -k2,2
  # 列为 T、a、轮数、平均 verify_us、平均 commit_us、两者之和
done
```