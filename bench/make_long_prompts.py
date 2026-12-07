#!/usr/bin/env python3
"""长上下文测试提示：把若干文本文件拼到目标字符数，末尾加指令。
英文 ≈ 4 字符/token，中文 ≈ 1.4 字符/token，代码 ≈ 3.3 字符/token（实际 token 数以 q4d_spec 打印的为准）。
用法：make_long_prompts.py <输出目录>
"""
import glob, os, sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
H = os.path.expanduser("~")
SRC = {
    "en": (sorted(glob.glob(f"{H}/src/llama.cpp/docs/**/*.md", recursive=True)), 4.0,
           "\n\nSummarize the documentation above in about 200 words, then list its three most important points."),
    "zh": (sorted(glob.glob(f"{H}/work/qwen4/docs/**/*.md", recursive=True)), 1.4,
           "\n\n请用大约 300 字总结上面这些文档的主要内容，再列出三个最重要的结论。"),
    "code": (sorted(glob.glob(f"{H}/src/llama.cpp/src/llama-*.cpp")), 3.3,
             "\n\nExplain what the code above does, then write a short Python function that mirrors the core logic of one of its helpers. Output the explanation first, then the code."),
}
for kind, (files, cpt, tail) in SRC.items():
    text = ""
    for f in files:
        try:
            t = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        text += f"\n\n===== {os.path.basename(f)} =====\n" + t
        if len(text) > 16000 * cpt:
            break
    for k in (2, 4, 8, 15):
        n = int(k * 1000 * cpt)
        body = text[:n]
        with open(f"{out}/{kind}_{k}k.txt", "w", encoding="utf-8") as fo:
            fo.write(body + tail)
    print(kind, len(files), "files,", len(text), "chars")
