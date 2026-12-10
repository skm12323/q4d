已在本地 worktree `attempt/idxsel-astra` 完成。生产代码只改了 [qsa_idx.cu](C:/Users/lenovo/Qwen-attempts/idxsel-astra/engine/src/q4d/qsa_idx.cu)，另加了独立对拍程序 [qsa_idx_check.cu](C:/Users/lenovo/Qwen-attempts/idxsel-astra/engine/microbench/qsa_idx_check.cu)。`git diff --check` 已通过。按要求未连接服务器，编译、逐位验证和性能数字均待 RTX 5090 实测。

### 成本估算与设计

| 每层 | 旧实现的成本依据 | 新实现的预期收益 |
|---|---|---|
| 选块 | 96K 有 24,576 个池，一行的 96 KiB 分数由一个 CTA 读取。首轮做 24,576 次共享原子加，四轮最多串行检查 1,024 个桶，加上末尾扫描共 20 次块同步。用 32K、96K 两点线性外推，T=1 固定项约 18.8 µs/层，T=13 约 23.2 µs/层。 | 每行用 8 个 CTA 分读连续区段，96K 时每 CTA 读 12 KiB。跳过共同高位，warp 内合并同桶更新，256 个线程并行找阈值桶。全同分直接输出，阈值桶恰好填满名额时提前结束。 |
| 多行打分 | 96K 的唯一池化键为 6 MiB。T=6、13 分别逻辑读取 36、78 MiB，实际 DRAM 流量取决于缓存。旧核每算 4 个池的一个头，共执行 20 条 warp shuffle。 | 池化键跨 T 行复用，两个长度的主体键读取都降到 6 MiB。8 个 lane 算一个池，同样 4 个池的一个头只需 3 条 warp shuffle。查询在 CTA 内复用，点积乘加数量保持原样。 |

那个“每轮串扫约 3 µs”的估计无法从两组总耗时单独推出，旧核是否 spill 也需要 `ptxas` 确认。新选块每个有效基数轮仍有 4 次 CTA 同步和 1 次 cluster 同步。**96K 的 60/90 µs 选块目标、150/200 µs 打分目标，以及短上下文无回退，都还需要实测。**

### 逐位一致性与资源

- **选块**沿用原来的 `idx_key`。每个池的输出位置等于它之前较大键的个数，加上之前同分键个数与同分配额的较小值。这同时决定跨 CTA 的同分取舍和升序输出位置。尾部仍为 `p, p-1, …`。`nv ≤ 512` 仍直接全选，不读分数、不做 cluster 同步，但启动形状也变成了 cluster。
- **打分**保留每个原 lane 的四项乘加顺序。原 XOR 树的 `16、8` 两级按相同配对在寄存器内完成，`4、2、1` 三级用 shuffle 完成，四个头依原序累加。各行分别检查自己的 `nv`。T=1 仍启动原来的 `k_idx_score<false>`。
- **资源**方面，新增两个普通 kernel，无新增 kernel 模板实例。选块为 `8 × 256` 线程/cluster，静态 SMEM 按声明约 **19.1 KiB/CTA**。打分为 128 线程、32 池/CTA，动态 SMEM 为 **2 KiB × T**，每线程跨行复用 32 个 FP32 键分量。独立程序会打印实际寄存器数、local memory 和静态 SMEM。
- **接入与回退**保持调用接口和每阶段一次 launch。两个新核均以 `pdl_sync()` 开头，长度取自设备端 `pos_n`。`Q4D_IDXSEL_OLD2=1` 恢复原基数选择，`Q4D_IDXSCORE_OLD=1` 恢复原打分，`Q4D_IDXSEL_OLD=1` 仍优先使用原双调路径。扩到 256K 时，把 `qsa_idx.cuh` 的 `IDX_MAX_POOLS` 改为 `65536` 后重编，选块静态 SMEM 约 **36.6 KiB/CTA**。旧双调路径仍限 4,096 池。

### 在 5090 上运行

**编译与独立对拍。** 程序在同一张 graph 中运行旧核与新核，改变 `pos_n` 后重放。选块覆盖随机、全零、大量同分、递增递减、512 池边界和容量上限。打分覆盖 T=1..13、非对齐 base/tail 分界，并逐位比较有效输出和行间填充。

```bash
set -e
cmake --build engine/build -j --target q4d_spec
nvcc -O3 -std=c++20 -arch=sm_120a --expt-relaxed-constexpr -Xptxas=-v \
  engine/microbench/qsa_idx_check.cu -o /tmp/qsa_idx_check

unset Q4D_IDXSEL_OLD Q4D_IDXSEL_OLD2 Q4D_IDXSCORE_OLD Q4D_NO_PDL
/tmp/qsa_idx_check
Q4D_NO_PDL=1 /tmp/qsa_idx_check
```

**端到端逐位验证与吞吐。**

```bash
for f in /tmp/agentp/agent_edit_0.txt /tmp/ctlp/ctl_code_{32,96}k.txt; do
  Q4D_VERIFY_CHECK=1 engine/build/q4d_spec "$M" 64 5 "@$f"
done
M="$M" bash bench/ctl_len.sh /tmp/ctlp /tmp/ctl_idx_new
```

**无 PDL 的 nsys 新旧对照。** 下面只捕获指定 T 的 20 次前向，输出每次前向 10 层合计的平均 µs。每个类别应有 200 次调用。16K 使用 32K 提示的后半段，实际 token 数以引擎日志为准。

```bash
python3 -c 'from pathlib import Path; s=Path("/tmp/ctlp/ctl_code_32k.txt").read_text(); print(s[len(s)//2:], end="")' \
  > /tmp/qsa_code_16k.txt

for f in /tmp/ctlp/ctl_code_{8,32,96}k.txt /tmp/qsa_code_16k.txt; do
  for t in 1 6 13; do
    for old in 0 1; do
      out="/tmp/idx_$(basename "$f" .txt)_T${t}_old${old}"
      Q4D_NO_PDL=1 Q4D_IDXSEL_OLD2=$old Q4D_IDXSCORE_OLD=$old \
      Q4D_VERIFY_BENCH=20 Q4D_VB_ONLY=$t \
        nsys profile -t cuda --capture-range=cudaProfilerApi \
          --cuda-graph-trace=node --export=sqlite -f true -o "$out" \
          engine/build/q4d_spec "$M" 64 5 "@$f" >"$out.log" 2>&1
      echo "$out"
      sqlite3 -header -column "$out.sqlite" "
        SELECT CASE WHEN s.value LIKE '%k_idx_select%' THEN 'select' ELSE 'score' END AS kind,
               count(*) AS calls, round(sum(k.end-k.start)/20000.0, 2) AS us_per_forward
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
        WHERE s.value LIKE '%k_idx_select%' OR s.value LIKE '%k_idx_score%'
        GROUP BY kind;"
    done
  done
done
```