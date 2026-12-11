#!/usr/bin/env python3
"""MTP 第二轮微调（N2）题单：智能体（edit / quote / multi）+ 代码生成，偏向引擎的主要负载。
与 bench/make_agent_prompts.py 的基准提示不重叠：排除基准用到的源文件目录（llama.cpp src/llama-*.cpp、gguf-py/gguf、
本仓库 bench/*.py、engine/tools）、文档（llama.cpp docs/*.md、本仓库 docs/M*.md）与 ~/logs。
模板与引擎一致：<|im_start|>user ... <|im_end|> <|im_start|>assistant <think>\n\n</think>\n\n。
导出上下文为 2048：提示截到约 2400 字符，n_predict 1100（智能体）/ 900（代码）。
用法：gen_prompts_n2.py <out.jsonl> [seed]
"""
import glob, json, os, random, re, sys

out = sys.argv[1]
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20261211)
H = os.path.expanduser("~"); L = f"{H}/src/llama.cpp"; R = f"{H}/work/qwen4"
MAXC = 2400

def tmpl(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def tmpl_multi(u1, a1, u2):
    return (f"<|im_start|>user\n{u1}<|im_end|>\n<|im_start|>assistant\n{a1}<|im_end|>\n"
            f"<|im_start|>user\n{u2}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()

def window(text, maxc=MAXC, minl=20):
    lines = text.splitlines()
    if len(lines) < minl: return None
    for _ in range(6):
        n = rng.randint(28, 48)
        s = rng.randint(0, max(0, len(lines) - n))
        w = "\n".join(lines[s:s + n])
        while len(w) > maxc and n > minl:
            n -= 4; w = "\n".join(lines[s:s + n])
        if len(w) <= maxc and len(w.strip()) > 400: return w
    return None

def funcs(code):
    py = re.findall(r"^\s*def ([A-Za-z_]\w*)\(", code, re.M)
    c = re.findall(r"^[A-Za-z_][\w:<>\*& ]*?\b([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?\{", code, re.M)
    return [f for f in (py or c) if f not in ("if", "for", "while", "switch", "return")]

def lang_of(p):
    return {".py": "python", ".c": "c", ".h": "c", ".cu": "cuda", ".cuh": "cuda", ".js": "javascript"}.get(os.path.splitext(p)[1], "cpp")

bench_excl = set(glob.glob(f"{L}/src/llama-*.cpp") + glob.glob(f"{L}/gguf-py/gguf/*.py") +
                 glob.glob(f"{R}/bench/*.py") + glob.glob(f"{R}/engine/tools/*.cpp"))
src = []
for pat in [f"{L}/ggml/src/*.c", f"{L}/ggml/src/*.cpp", f"{L}/ggml/src/ggml-cpu/*.c", f"{L}/ggml/src/ggml-cpu/*.cpp",
            f"{L}/ggml/src/ggml-cuda/*.cu", f"{L}/common/*.cpp", f"{L}/common/*.h", f"{L}/tools/*/*.cpp",
            f"{L}/tools/*/*.py", f"{L}/examples/*/*.cpp", f"{L}/examples/*/*.py", f"{L}/scripts/*.py", f"{L}/convert_*.py",
            f"{L}/src/models/*.cpp", f"{R}/engine/src/q4d/*.cpp", f"{R}/engine/src/q4d/*.cu", f"{R}/docs/draft-train/tools/*.py",
            f"{R}/tools/*.py"]:
    src += sorted(glob.glob(pat))
src = [p for p in src if p not in bench_excl and os.path.getsize(p) > 1500]
docs = []
for pat in [f"{L}/tools/*/README.md", f"{L}/examples/*/README.md", f"{L}/docs/*/*.md", f"{L}/ggml/*.md",
            f"{R}/docs/*.md", f"{R}/docs/*/*.md"]:
    docs += sorted(glob.glob(pat))
docs = [d for d in docs if not re.match(r".*/docs/M[^/]*\.md$", d) and os.path.getsize(d) > 2500]
print(f"sources {len(src)}, docs {len(docs)}", file=sys.stderr)

EDITS = [
    lambda f: "Add a one-line comment directly above the definition of every function in this code, briefly describing what it does. Do not change anything else.",
    lambda f: f"Rename `{f[0]}` to `{f[0]}_impl` everywhere it appears in this code. Do not change anything else.",
    lambda f: f"At the start of `{f[-1]}`, add input validation that rejects invalid arguments, matching the code's style. Do not change anything else.",
    lambda f: f"Add a debug log statement at the very beginning of `{f[0]}` that prints its name. Do not change anything else.",
    lambda f: "Replace every magic number literal used in a computation with a named constant defined at the top of the snippet. Do not change anything else.",
    lambda f: f"Make `{f[0]}` return early when its first argument is null/empty (add the check at its start). Do not change anything else.",
    lambda f: "Fix the indentation to use 4 spaces consistently and remove trailing whitespace. Do not change anything else.",
    lambda f: "把这段代码里所有的注释翻译成中文，代码本身保持不变。",
    lambda f: f"在函数 `{f[0]}` 的开头加一行注释，说明它的作用。其余内容保持不变。",
]
QUOTES = [
    "Reproduce the text above verbatim, but convert every bullet list into a numbered list. Do not change any other wording.",
    "Reproduce the text above verbatim, adding a line number at the start of every line (format `N: `).",
    "Copy the text above exactly, but wrap every code identifier (words in backticks) in bold as well. Keep all other wording unchanged.",
    "Rewrite the text above as a Markdown table where each section heading is a row and its first sentence is the second column. Quote sentences verbatim.",
    "Quote verbatim every sentence above that mentions a command-line flag or option, one per line, in the original order.",
    "把上面的文字原样复述一遍，但把所有一级和二级标题改成加粗的普通段落。不要改动其他任何文字。",
    "逐行原样复制上面的内容，并在每个代码块前加一行说明“以下为原文代码”。",
]
TAIL_CODE = "\n\nOutput the complete modified code in a single code block and nothing else."
TAIL_CODE_ZH = "\n\n只输出修改后的完整代码，放在一个代码块里，不要其他内容。"

recs = []
def add(cat, fam, text, n_pred, lang="en"):
    recs.append({"split": "train", "cat": cat, "lang": lang, "family": fam, "src": "n2-original", "license": "team-original",
                 "tmpl": "n2-v1", "n_predict": n_pred, "text": text, "sampling": "greedy", "seed": 0})

# 智能体 edit
pool = src[:]; rng.shuffle(pool)
k = 0
for p in pool * 3:
    if k >= 420: break
    w = window(read(p))
    if not w: continue
    fs = funcs(w)
    if len(fs) < 1: continue
    fs = fs + fs
    ins = EDITS[k % len(EDITS)](fs)
    zh = any("一" <= ch <= "鿿" for ch in ins)
    rel = os.path.relpath(p, H)
    user = f"Here is part of the file `{rel}`:\n\n```{lang_of(p)}\n{w}\n```\n\n{ins}{TAIL_CODE_ZH if zh else TAIL_CODE}"
    add("agent", "agent_edit", tmpl(user), 1100, "zh" if zh else "en"); k += 1
# 智能体 quote
pool = docs[:]; rng.shuffle(pool)
k = 0
for p in pool * 4:
    if k >= 180: break
    w = window(read(p), maxc=2200)
    if not w: continue
    q = QUOTES[k % len(QUOTES)]
    zh = any("一" <= ch <= "鿿" for ch in q)
    add("agent", "agent_quote", tmpl(f"{w}\n\n{q}"), 1100, "zh" if zh else "en"); k += 1
# 智能体 multi：上一轮回答 = 原文件（与基准同一构造方式），再提新修改
pool = src[:]; rng.shuffle(pool)
k = 0
for p in pool * 3:
    if k >= 180: break
    w = window(read(p), maxc=2000)
    if not w: continue
    fs = funcs(w)
    if not fs: continue
    fs = fs + fs
    rel = os.path.relpath(p, H)
    u1 = f"Show me the relevant part of `{rel}`."
    a1 = f"```{lang_of(p)}\n{w}\n```"
    u2 = EDITS[(k + 3) % 7](fs) + TAIL_CODE
    add("agent", "agent_multi", tmpl_multi(u1, a1, u2), 1100); k += 1
# 代码生成
LANGS = ["Python", "C++", "Rust", "Go", "TypeScript", "C"]
TASKS = [
    "an LRU cache with get/put in O(1)", "a trie supporting insert, search and prefix counting", "union-find with path compression and union by rank",
    "a topological sort that detects cycles", "a token-bucket rate limiter", "a minimal JSON tokenizer", "Dijkstra's shortest paths with a binary heap",
    "a thread-safe bounded queue", "an INI file parser", "a ring buffer with overwrite-on-full", "binary search over a sorted array returning insertion point",
    "a matrix multiply with cache blocking", "an interval merge function with tests", "a command-line argument parser for --key=value flags",
    "a simple expression evaluator for + - * / and parentheses", "run-length encoding and decoding", "a K-way merge of sorted lists",
    "a sliding-window maximum", "a bloom filter", "a consistent-hash ring", "a retry helper with exponential backoff", "a CSV reader handling quoted fields",
    "an in-memory key-value store with TTL expiry", "a quickselect for the k-th smallest element", "a base64 encoder/decoder",
    "a priority scheduler for timed tasks", "a skip list", "a Levenshtein distance function", "a simple HTTP request line parser", "unit tests for a stack implementation",
]
STYLES = ["Write {t} in {l}. Include brief comments.", "Implement {t} in {l}, then show a short usage example.",
          "用 {l} 实现{t}，并给出简短注释。", "Write idiomatic {l} code for {t}. Keep it under 120 lines."]
combos = [(t, l, s) for t in TASKS for l in LANGS for s in STYLES]
rng.shuffle(combos)
for t, l, s in combos[:300]:
    zh = "用" in s
    add("code", "code_zh" if zh else "code_en", tmpl(s.format(t=t, l=l)), 900, "zh" if zh else "en")

rng.shuffle(recs)
with open(out, "w", encoding="utf-8") as f:
    for i, r in enumerate(recs):
        r = {"id": f"n2_{i:05d}", **r}
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print(len(recs), Counter(r["family"] for r in recs), file=sys.stderr)
