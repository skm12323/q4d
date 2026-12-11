[下载完整 unified diff，可在 llama.cpp 根目录直接 `git apply`](C:/Users/lenovo/Qwen-attempts/prefillqc-astra/engine/patches/llama-qsa-qchunk.patch)

已修改本地 6 个源码副本。建议首测 **`QWEN4_QSA_QCHUNK=256`、`-b 4096 -ub 4096`，关闭 CUDA 零拷贝**。在 1M 深度，这把单个 `sel` 从 **8 GiB 降到 512 MiB**，单个 `score` 从 **4 GiB 降到 256 MiB**，整批池掩码输入从 **2 GiB 降到约 65 MiB**。

补丁已通过本地 `git apply --check`，实际应用后逐字节匹配修改后的副本。未连接服务器。本地缺少完整分支和 CUDA 构建，因此 **32 GB 上的实际峰值、选池逐列一致性以及两个吞吐目标仍待实机验证**。

### 实现

- **按查询分块，保留整个 ubatch 的投影和缓存写入。** 每层只更新一次索引器缓存和注意力 K/V。每块执行原来的 `lightning_indexer → top_k → top_k_mask → FA`，消费完本块的 FA 输出，再把下一块的依赖展开进图。各块按原 token 偏移写入输出，避免反复拼接越来越长的前缀。
- **共享最终交给 FA 的 K/V。** 分块循环位于 K/V 的 `permute`、转置和必要的类型转换之后。所有块引用同一对 tensor，调度器可以复用整层搬运。这里直接对每块重新调用原 `build_attn_mha` 会创建不同的 K/V 视图，有重复搬运风险。
- **池掩码沿用原来的可见区间。** 对每个 token，仍按原有 rank 或位置逻辑算出可见池区间。每 64 个池用一个 I32 编码区间的两个边界，在层所在设备查表，恢复本块的 F16 `+0/-inf`。编码和字典共用一个输入，尾部 cell 仍取原 `tail_idxs`。整个过程没有新增设备回读或显式 host 同步。
- **开关默认关闭。** 未设置、设为 `0`、查询数不超过块长、多 KV stream、未启用 FA 或未启用融合 `top_k_mask` 时，均走原图。启用时保留完整池轴及池顺序，每个查询仍与原来相同的池打分。FA 的查询分组可能改变浮点归约的末位。

### 显存、PCIe 与吞吐

设 `N=n_kv`，`P=n_pool≈N/4`，`B=ubatch`，`c=查询块长`。按题给口径，10 层 QSA，每层每个 cell 的 K、V 各 `R=1024` 字节。下表的显存项用于比较主要张量，实际峰值还取决于生命周期、top-k/FA 工作区、其余模型层和调度器。

| 方案 | 主要张量字节数 | 每 ubatch 的主要 PCIe 量 |
|---|---|---|
| 原图，整层搬运 | `sel=2NB`，`score=4PB`，池掩码 `2PB` | K/V 读约 `2×10×R×N`，另有稠密掩码输入 |
| 只分查询，保留稠密池掩码 | `sel=2Nc`，`score=4Pc`，整批池掩码仍为 `2PB` | K/V 同上。若各层分别上传主机掩码切片，掩码流量还会重复 |
| **本补丁** | `sel=2Nc`，`score=4Pc`，块掩码 `2Pc`。查表临时量 `4Pc` 可在打分前释放 | K/V 同上。单 GPU 的整批掩码输入为 `4(P/64)B + 1.03 MiB` |
| 按整批选中并集收集 | 每层紧凑 K/V 为 `2RU`，块掩码 `2Uc`，另需并集与重映射工作区。`U` 是该层不同 cell 数 | 理想 K/V 读量为 `2R × ΣU层`。普通 `ggml_get_rows` 若先由调度器搬整张源视图，仍会支付整层流量 |

选择分块是因为它直接消除了限制 `ubatch=4096` 的大张量，收益也不依赖选池重合率。并集方案在 `U≪N` 时才有额外的 PCIe 优势，还需要能从 pinned 源直接收集的实现，以及无需回读 `U` 的设备端重映射。

**吞吐预算。** `B=4096` 时，1M 和 256K 深度每批的注意力 K/V 读取分别约为 **20 GiB 和 5 GiB**。按仓库记录的 56.5 GB/s 顺序 H2D 带宽计算，纯搬运约 **0.38 s 和 0.095 s**。达到 3K 和 5K tok/s，整批必须分别在 **1.365 s 和 0.819 s** 内完成。用题给的 7.8K tok/s 作为计算时间参考，再串行加上搬运时间，得到约 **4.5K 和 6.6K tok/s** 的乐观估算。深处索引打分、掩码恢复和调度开销都会消耗这段余量。[仓库带宽与既有测速记录](C:/Users/lenovo/Qwen-attempts/prefillqc-astra/docs/TODO.md)

`LLAMA_KV_HOST=2` 还要加索引器流量。按 F16 的 `raw | pooled` 行计算，每行 `2×128×2=512 B`。1M 容量下，若十层各跨 PCIe 搬一次完整索引器存储视图，就额外增加约 **5 GiB/批**。若在主机完成 gather，只传 F32 pooled 结果，这一项约为 `10×4×128×P`，即 **1.25 GiB/批**。两种放置的吞吐需分别记录。

### 服务器验证命令

以下假设 `$M` 是模型的绝对路径，补丁已放到服务器工作仓库的 `engine/patches/`。`-ot` 沿用仓库基准对 PLE 表的放置，`-b 4096` 保证逻辑 batch 容得下指定的 ubatch。

```bash
set -euo pipefail
L="$HOME/src/llama.cpp"
Q="$HOME/work/qwen4"
PATCH="$Q/engine/patches/llama-qsa-qchunk.patch"
LOG=$(mktemp -d)
echo "$LOG"

git -C "$L" apply --check "$PATCH"
git -C "$L" apply "$PATCH"
cmake --build "$L/build" --target llama-bench -j
cmake --build "$Q/engine/build" --target q4d_spec -j

unset GGML_CUDA_HOST_ZERO_COPY
bench=("$L/build/bin/llama-bench" -m "$M" -ngl 99 -fa 1
       -ot per_layer_token_embd=CPU -p 4096 -n 0 -b 4096 -r 3)

# 显存 KV，32K，同一个二进制比较开关
for c in 0 256; do
  env -u LLAMA_KV_HOST QWEN4_QSA_QCHUNK="$c" \
    "${bench[@]}" -ub 4096 -d 32768 2>&1 | tee "$LOG/device-c$c.log"
done

# 主机 KV，覆盖两个深度、两种缓存放置和两种 ubatch
for host in 1 2; do
  for depth in 262144 1040384; do
    for ub in 2048 4096; do
      LLAMA_KV_HOST="$host" QWEN4_QSA_QCHUNK=256 \
        "${bench[@]}" -ub "$ub" -d "$depth" 2>&1 |
        tee "$LOG/host$host-d$depth-ub$ub.log"
    done
  done
done

# 96K 引擎对拍，同时比较两次运行的贪心 token
for c in 0 256; do
  env -u Q4D_NO_GPULOOP LLAMA_KV_HOST=1 Q4D_UBATCH=4096 \
    QWEN4_QSA_QCHUNK="$c" Q4D_VERIFY_CHECK=1 \
    Q4D_DUMP_TOKENS="$LOG/tokens-c$c.txt" \
    "$Q/engine/build/q4d_spec" "$M" 64 5 @/tmp/ctlp/ctl_code_96k.txt \
    2>&1 | tee "$LOG/spec-c$c.log"
  grep -F 'q4d: prefill' "$LOG/spec-c$c.log"
  grep -F '(GPU == GREEDY)' "$LOG/spec-c$c.log"
done
cmp "$LOG/tokens-c0.txt" "$LOG/tokens-c256.txt"
```

本地数值检查覆盖了 192 个池上的全部 **18,721 个可见区间**，并检查了 1M 深度附近的边界，恢复出的 F16 掩码逐位一致。另用模拟 FA 验证了 **36 组**查询步幅、输出偏移和非整块结尾。服务器上的 `GPU == GREEDY` 检查单次运行的解码一致性，最后的 `cmp` 额外检查开关两次运行的贪心输出。