#!/usr/bin/env python3
"""超长上下文提示（32K–100K token）：拼接 llama.cpp / ggml 源码（约 3.3 字符/token），末尾加指令。
用法：make_xl_prompts.py <输出目录>
"""
import glob, os, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
H = os.path.expanduser("~")
files = sorted(glob.glob(f"{H}/src/llama.cpp/src/*.cpp")) + sorted(glob.glob(f"{H}/src/llama.cpp/ggml/src/*.c")) + \
        sorted(glob.glob(f"{H}/src/llama.cpp/ggml/src/ggml-cuda/*.cu"))
text = ""
for f in files:
    text += f"\n\n===== {os.path.relpath(f, H + '/src/llama.cpp')} =====\n" + open(f, encoding="utf-8", errors="ignore").read()
    if len(text) > 110000 * 3.3: break
tail = "\n\nWhich file above defines the function that loads model tensors, and what does it do? Answer in about 150 words, then show a short Python sketch of the same idea."
for k in (32, 64, 100):
    open(f"{out}/xl_code_{k}k.txt", "w", encoding="utf-8").write(text[: int(k * 1000 * 3.3)] + tail)
print(len(files), "files,", len(text), "chars")
