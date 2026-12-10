已在 `attempt/kvtier-astra` 实现主机 base KV 的 GPU 热缓存，覆盖单 token 解码和 T=1..13 验证。仅做了本地静态检查，`git diff --check` 通过。未连接服务器或编译，逐位一致性和 96K ≥ 400 tok/s 仍待 5090 验证。

### 改动与设计

- **启用与预热。** `attach` 通过 `cudaPointerGetAttributes` 确认 K、V 都在可映射的主机内存，并检查 `4*S ≤ n_base`。`Q4D_KV_CACHE_POOLS` 默认 8192，设为 0 关闭。每次 attach 都把最后 S 个池连续拷入显存，最后一个池只拷有效 cell。显存 base 继续走原注意力路径，每步额外 GPU 发射数为 0。
- **规划与补拷。** 每个启用缓存的 QSA 层每次前向增加两个 kernel。第一个标记本次使用的槽并分配 miss。淘汰时优先保留最后 16K cell 和最近两次前向命中的池。第二个用多 CTA 按 `uint4` 拷贝 K/V，同时原位改写 base cell 编号。cell 顺序、tail 编号和注意力归约顺序均保留，`Q4D_DUMP_SEL` 仍在改写前执行。
- **深验证与 graph。** T=13 的全部行通过共享内存位图去重，每个缺失池最多拷一次。13 行的保守上界是 `13 × 513 = 6669` 池，默认 8192 槽可容纳。配置较小时，若实际并集超出容量，该层本次前向保留原始 cell 并直接读主机 base。步号、淘汰指针和回退决定都在设备上，两个 kernel 均使用现有 PDL 入口。
- **对拍与统计。** `Q4D_VERIFY_CHECK` 先用直读 base 的贪心解码生成参考 logits 和隐藏状态，再检查缓存解码、各 T 验证和前缀提交。`Q4D_KV_CACHE_STATS=1` 在下一次 attach 或析构时输出十层合计的 `miss pools/forward` 和回退次数。一次 T 行验证计为一次 forward。

主要代码在 [kv_cache.cu](C:/Users/lenovo/Qwen-attempts/kvtier-astra/engine/src/q4d/kv_cache.cu)、[解码入口](C:/Users/lenovo/Qwen-attempts/kvtier-astra/engine/src/q4d/decode.cpp:264)、[验证入口](C:/Users/lenovo/Qwen-attempts/kvtier-astra/engine/src/q4d/decode_verify.cpp:247) 和 [逐位对拍](C:/Users/lenovo/Qwen-attempts/kvtier-astra/engine/tools/q4d_spec.cpp:28)。

### 显存与预期收益

默认十层的 K/V 槽共 **640 MiB**，96K 的映射、时间戳和任务表合计约 **2.4 MiB**。

按你给出的 5 µs/次发射和 50–56 GB/s 估算，全命中时每层两次发射预算约 **10 µs**，另加设备上的查表和重映射。每个完整 miss 池增加 8 KiB，折合 **0.15–0.16 µs/池**的纯传输时间。若实际 miss 接近已有模拟，十层每步 PCIe 读取会从约 40 MiB 降到 **1.2–2.0 MiB**，对应 **22–42 µs** 纯传输。实际淘汰策略、短批次带宽和 graph 发射成本都会影响端到端结果。

### 在 5090 上运行

```bash
cmake --build engine/build --target q4d_spec -j

(
  export LLAMA_KV_HOST=1 GGML_CUDA_HOST_ZERO_COPY=1

  # 直读 base 参考值，对拍缓存解码、T=1..13 和所有前缀提交
  for k in 32 96; do
    Q4D_VERIFY_CHECK=1 engine/build/q4d_spec "$M" 64 5 \
      "@/tmp/ctlp/ctl_code_${k}k.txt" || exit 1
  done

  # 同一 96K 提示，比较主机直读与默认热缓存
  for s in 0 8192; do
    Q4D_KV_CACHE_POOLS=$s Q4D_KV_CACHE_STATS=1 Q4D_UBATCH=2048 \
      engine/build/q4d_spec "$M" 256 5 @/tmp/ctlp/ctl_code_96k.txt || exit 1
  done
)

# 默认显存 KV 回归
env -u LLAMA_KV_HOST -u GGML_CUDA_HOST_ZERO_COPY Q4D_VERIFY_CHECK=1 \
  engine/build/q4d_spec "$M" 64 5 @/tmp/ctlp/ctl_code_96k.txt

env -u LLAMA_KV_HOST -u GGML_CUDA_HOST_ZERO_COPY M="$M" \
  bash bench/ctl_len.sh
```

96K 缓存组重点看 `gpu loop` 的 tok/s、`GPU == GREEDY`，以及最后一个统计区间的 `miss pools/forward`。默认 8192 槽的 `bypassed layer-forwards` 应为 **0**。