已在 `attempt/upmix-sol` worktree 完成 HC up_mix 访存重排和微基准。本地通过了 `git diff --check` 和 T=1–6 的静态索引检查。编译、逐位对拍和计时待 RTX 5090 验证。

### 改动与设计

- 每个 CTA 用 16 B `cp.async` 在 `pdl_sync()` 前搬运 32 个 d 的 Q8_0 权重。同步上游后，先算 `sc` 和 `lo`，再等权重到齐。四路 gate 由不同 warp 计算，每个 gate 保留原 lane 映射、`b=0..7` 累加和 XOR 归约。随后按 `s=0..3` 混合，每 32 个连续 d 仍量化成一个 q8_1 块。[kernels.cu](C:/Users/lenovo/Qwen-attempts/upmix-sol/engine/src/q4d/kernels.cu:171)
- T=1 用独立模板实例。T=2 默认每行一个 CTA，T=3–6 默认两行共享权重、各用独立 warp，奇数 T 的最后一个 CTA 只写有效行。默认选择基于 CTA 数和权重复用，5090 上可用 `Q4D_UPMIX_MODE=single` 或 `pair` 对比。`Q4D_UPMIX_OLD=1` 回退到原调度。[调度入口](C:/Users/lenovo/Qwen-attempts/upmix-sol/engine/src/q4d/kernels.cu:1420)
- `upmix_bench` 对 T=1–6 分别捕获新旧 graph。每张 graph 连续发射 81 次，使用 81 份独立随机权重。基准报告平均 µs/次，逐位比较 `mixed`、`v` 和 `qm`，发现差异时打印首处位置并返回非零。[upmix_bench.cpp](C:/Users/lenovo/Qwen-attempts/upmix-sol/engine/tools/upmix_bench.cpp:93)

### 预期耗时

以下是无 PDL 的估计。是否达到目标以 5090 实测为准。

| 路径 | 原耗时，µs/次 | 预计，µs/次 | 目标，µs/次 |
|---|---:|---:|---:|
| T=1 | 5.01 | 2.5–3.1 | ≤ 2.8 |
| T=3 | 7.30 | 3.3–4.3 | ≤ 3.5 |

### 5090 验证命令

从仓库根目录运行。`M` 可指向本次对拍使用的 GGUF 首分片。

```bash
export M="${M:-$HOME/models/mtp-ft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
unset Q4D_UPMIX_OLD Q4D_UPMIX_MODE Q4D_HC_ROWS Q4D_UPMIX_DPW Q4D_UPMIX_DPW2 Q4D_NO_PDL

cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j --target upmix_bench q4d_bench q4d_spec

# PDL 开启时的 graph 对拍，再测无 PDL 的两种多行调度
engine/build/upmix_bench
for mode in single pair; do
  Q4D_NO_PDL=1 Q4D_UPMIX_MODE="$mode" engine/build/upmix_bench
done

# T=1，用原 kernel 作基线，只比较生成文本
Q4D_UPMIX_OLD=1 engine/build/q4d_bench "$M" 256 > /tmp/upmix-old.txt
engine/build/q4d_bench "$M" 256 > /tmp/upmix-new.txt
python3 - <<'PY'
from pathlib import Path

old, new = [
    Path(f"/tmp/upmix-{side}.txt").read_bytes().rsplit(b"\n----\nprompt ", 1)
    for side in ("old", "new")
]
assert len(old) == len(new) == 2, "q4d_bench output incomplete"
assert old[0] == new[0], "generated text differs"
print("T=1 text: byte-identical")
PY

# 回归套件的 9 组都应同时匹配 GREEDY
bash bench/m4_suite.sh engine/build/q4d_spec "1 2 3" | tee /tmp/upmix-m4.log
test "$(grep -c 'SPEC == GREEDY' /tmp/upmix-m4.log)" -eq 9
test "$(grep -c 'GPU == GREEDY' /tmp/upmix-m4.log)" -eq 9

# 无 PDL 分项，d=2 同时覆盖 T=1 和 T=3
Q4D_UPMIX_OLD=1 bash bench/nsys_verify.sh 2 /tmp/upmix-old-nsys k_hc_up_mix
bash bench/nsys_verify.sh 2 /tmp/upmix-new-nsys k_hc_up_mix
```