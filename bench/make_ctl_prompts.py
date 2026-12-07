#!/usr/bin/env python3
"""同内容、不同长度的对照提示：结尾固定（一段材料 + 指令），前面拼不同长度的无关 ggml 源码作填充。
填充取同一段源码的末尾 n 个字符，所以短提示是长提示的后缀：紧挨结尾的内容在各长度下相同。
生成内容主要取决于结尾，不同长度下的接受率差异主要来自上下文长度本身。
用法：make_ctl_prompts.py <输出目录>
输出：ctl_<结尾名>_<k>k.txt，k ∈ {2, 8, 32, 64, 96}（总长度目标，单位千 token，近似）
"""
import glob, os, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
H = os.path.expanduser("~"); L = f"{H}/src/llama.cpp"; R = f"{H}/work/qwen4"
CPT = 3.3  # 源码约 3.3 字符/token

filler = ""
for f in sorted(glob.glob(f"{L}/ggml/src/*.c")) + sorted(glob.glob(f"{L}/ggml/src/ggml-cuda/*.cu")) + \
         sorted(glob.glob(f"{L}/ggml/src/ggml-cpu/*.c")):
    filler += f"\n\n===== {os.path.relpath(f, L)} =====\n" + open(f, encoding="utf-8", errors="ignore").read()
    if len(filler) > 100000 * CPT: break
assert len(filler) > 96000 * CPT, len(filler)

def rd(p, n): return open(p, encoding="utf-8", errors="ignore").read()[:n]
tails = {
    "code": ("\n\n===== src/llama-sampling.cpp (excerpt) =====\n" + rd(f"{L}/src/llama-sampling.cpp", 4500) +
             "\n\nExplain what the code in the last excerpt (src/llama-sampling.cpp) does, in about 150 words, "
             "then rewrite its core idea as a short Python function."),
    "prose": ("\n\n===== README.md (excerpt) =====\n" + rd(f"{L}/README.md", 4500) +
              "\n\nSummarize the README excerpt above for a new user in about 200 words, as a short guide."),
    "zh": ("\n\n===== docs/M4-PROGRESS.md（节选）=====\n" + rd(f"{R}/docs/M4-PROGRESS.md", 2500) +
           "\n\n请用中文概括上面这份进度文档节选的要点，约 300 字，分条列出。"),
}
for name, tail in tails.items():
    tail_tok = len(tail) / (1.5 if name == "zh" else CPT)
    for k in (2, 8, 32, 64, 96):
        n = max(0, int((k * 1000 - tail_tok) * CPT))
        pre = filler[-n:] if n else ""
        open(f"{out}/ctl_{name}_{k}k.txt", "w", encoding="utf-8").write(pre + tail)
print("filler", len(filler), "chars; tails", {k: len(v) for k, v in tails.items()})
