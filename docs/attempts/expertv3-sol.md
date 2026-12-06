已在 `attempt/expertv3-sol` worktree 实现专家 GEMV v3，默认用于 T=2..4。`Q4D_EXPERT_V3=0` 可回退到旧 kernel。T=1 直接发射旧模板实例，稳态发射路径没有新增分支。

- **门控/升维 Q4_K、Q5_K**。首块权重走 TMA 时，CTA 同时重排 q8_1 激活。计算时每列、每超块按 `int2` 和 `float4` 读取，分别承载两组 DP4A 输入和四个 scale/sum 值。scale/min 从一次 16 B 权重头读取中解包。[gemv.cu](/C:/Users/lenovo/Qwen-attempts/expertv3-sol/engine/src/q4d/gemv.cu:848)
- **降维 Q5_K、Q6_K**。每个 lane 读取一次自己负责的两个激活超块，在整个条带的多行间复用。Q6_K 的第一个超块用对齐的 32 位读取，字节减 32 用精确的打包整数运算。
- **逐位一致与 PDL**。保留每个 lane 的浮点表达式和超块累加顺序、`warp_sum` 蝶形顺序、WPR=2 合并与 `y_scale` 乘法。路由和激活仍在 `pdl_sync()` 后读取，沿用现有条带数、双缓冲和 graph 发射入口。
- **微基准**。`expert_bench` 用 40 层独立随机权重捕获新旧两张 graph，覆盖四种权重组合和 T=1..4。每层有 8T 个活跃专家，T=2 复现验证路径的 32 槽表。报告新旧 µs/层，逐位检查输出和空槽，对拍失败返回非零。[expert_bench.cpp](/C:/Users/lenovo/Qwen-attempts/expertv3-sol/engine/tools/expert_bench.cpp:253)

**T=3 循环内估计**

| 路径 | 预计 µs/层 |
|---|---:|
| 门控/升维 Q4_K | 18–22 |
| 门控/升维 Q5_K | 20–25 |
| 降维 Q5_K | 11–14 |
| 降维 Q6_K | 12–16 |

≤20 / ≤13 µs 仍待 5090 验收。微基准按全部 24 个专家活跃计时，实际验证循环的并集占用会随路由变化。已做源码复查和 diff 空白检查。没有连接服务器，也没有执行编译、对拍或计时。

**5090 验证命令**

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j"$(nproc)" --target expert_bench q4d_bench q4d_spec

engine/build/expert_bench
Q4D_NO_PDL=1 engine/build/expert_bench
Q4D_FUSE=1 engine/build/expert_bench
```

用改动前的 `0e9d28a` 比较 T=1 生成文本，末尾计时行单独查看。

```bash
export M=/path/to/model-00001-of-00002.gguf
git worktree add --detach /tmp/q4d-before-v3 0e9d28a
cmake -S /tmp/q4d-before-v3/engine -B /tmp/q4d-before-v3/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/q4d-before-v3/build -j"$(nproc)" --target q4d_bench

/tmp/q4d-before-v3/build/q4d_bench "$M" 256 > /tmp/q4d-t1-before.txt
Q4D_EXPERT_V3=1 engine/build/q4d_bench "$M" 256 > /tmp/q4d-t1-after.txt
python3 -c 'import sys; from pathlib import Path; a,b=[Path(p).read_bytes().rsplit(b"\n----\n",1) for p in sys.argv[1:]]; assert len(a)==len(b)==2 and a[0]==b[0], "T=1 text mismatch"; print("T=1 text PASS")' \
  /tmp/q4d-t1-before.txt /tmp/q4d-t1-after.txt
tail -n 1 /tmp/q4d-t1-{before,after}.txt

Q4D_EXPERT_V3=1 bash bench/m4_suite.sh engine/build/q4d_spec "1 2 3"
Q4D_EXPERT_V3=0 bash bench/nsys_verify.sh 2 /tmp/expert-v2-t3 k_expert_gemv
Q4D_EXPERT_V3=1 bash bench/nsys_verify.sh 2 /tmp/expert-v3-t3 k_expert_gemv
```