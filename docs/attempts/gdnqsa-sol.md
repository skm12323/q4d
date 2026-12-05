已在 `attempt/gdnqsa-sol` worktree 实现。`git diff --check` 和槽位回绕、池化边界的静态检查已通过。未连接服务器，CUDA 编译、逐位对拍和计时待 5090 验证。

| 改动 | 设计 | 预期节省 |
|---|---|---:|
| GDN 批量 pre | 每层一次发射，卷积历史在寄存器中按行推进，每行写出 conv 快照。 [kernels.cu](C:/Users/lenovo/Qwen-attempts/gdnqsa-sol/engine/src/q4d/kernels.cu:321) | T=3 约 **55–80 µs** |
| GDN 融合实验 | `Q4D_GDN_FUSED=1` 开启。每个 CTA 处理一个 V 头，将 pre、recur、out_norm 合并，按原归约次序计算。T=1 有独立模板实例。融合后每层只有 32 个 CTA，实际收益取决于状态带宽和寄存器压力。 [kernels.cu](C:/Users/lenovo/Qwen-attempts/gdnqsa-sol/engine/src/q4d/kernels.cu:453) | 相对默认路径，目标 T=1 **30–70 µs**、T=3 **20–60 µs**，可能回退 |
| 免拷贝提交 | GDN、conv 和 PLE 共用五槽环。GPU 接受和主机 `commit()` 都切换当前槽，下一窗口的写槽排除当前槽。普通 T=1 图按槽绑定直接指针，GPU 循环退出时同步槽号。 [spec_kernels.cu](C:/Users/lenovo/Qwen-attempts/gdnqsa-sol/engine/src/q4d/spec_kernels.cu:57) [decode_verify.cpp](C:/Users/lenovo/Qwen-attempts/gdnqsa-sol/engine/src/q4d/decode_verify.cpp:185) | GPU 提交约 **50–55 µs/轮** |
| QSA 批处理 | 五个阶段各发射一次。池化读取本窗投影并做 FP16 往返，后续按各行位置限制可见块和 KV，保留并列规则、cell 顺序与归约顺序。短上下文仍写索引缓存，跳过查询准备和评分。 [qsa_idx.cu](C:/Users/lenovo/Qwen-attempts/gdnqsa-sol/engine/src/q4d/qsa_idx.cu:53) | 短上下文 T=3 约 **140–220 µs** |

估算以题中的无 PDL 剖析为口径。新增和改造的 kernel 使用 `q4d_launch` 和 `pdl_sync()`，普通 T=1 使用独立实例。

### 5090 验证命令

在仓库根目录运行。`BASE` 指向用相同工具链编译的 `15b1b38` 基线构建目录，`PROMPT` 用历史同口径提示。

```bash
BASE=/path/to/baseline/build
MODEL=/path/to/shard1.gguf
PROMPT='替换为历史同口径提示'
NEW="$PWD/engine/build-m4-gdnqsa"
LOG=$(mktemp -d)

cmake -S engine -B "$NEW" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$HOME/src/llama.cpp"
cmake --build "$NEW" -j --target q4d_bench q4d_spec

unset Q4D_NO_GPULOOP Q4D_NO_PDL
export Q4D_SUBVOCAB="$PWD/engine/data/sub64k_p1.i32"

for variant in base batch fused; do
  case "$variant" in
    base)  bin="$BASE"; fused=0 ;;
    batch) bin="$NEW";  fused=0 ;;
    fused) bin="$NEW";  fused=1 ;;
  esac

  Q4D_GDN_FUSED=$fused Q4D_TIMING=1 flock "$HOME/gpu.lock" \
    "$bin/q4d_bench" "$MODEL" 256 "$PROMPT" >"$LOG/$variant.bench"
  cmp <(head -n -2 "$LOG/base.bench") <(head -n -2 "$LOG/$variant.bench")

  for d in 1 2 3; do
    Q4D_GDN_FUSED=$fused Q4D_SPEC_LOG="$LOG/$variant-d$d.phases" \
      flock "$HOME/gpu.lock" "$bin/q4d_spec" "$MODEL" 256 "$d" "$PROMPT" \
      >"$LOG/$variant-d$d.spec"
    grep -F '(SPEC == GREEDY)' "$LOG/$variant-d$d.spec"
    grep -F '(GPU == GREEDY)' "$LOG/$variant-d$d.spec"
  done
done
```

`.phases` 里第二段从 `0 D…` 开始的记录是预热后的正式运行。取这段的 `draft_us`、`verify_us`、`commit_us` 和 `catchup_us` 中位数。复测无 PDL 口径时设 `Q4D_NO_PDL=1` 并换一个日志目录。QSA 边界对拍再用预填充略低于 2051 token 的提示跑一次 d3，让生成跨过 2051/2052，并核对拒绝后的续写。