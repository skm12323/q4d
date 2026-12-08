#!/usr/bin/env python3
"""编码智能体类基准（P4）：输出大量复用上下文里已有文本的提示，三类各 8 条。
  edit  ：给一个源文件，提出修改，要求输出完整的修改后文件
  quote ：给文档 / 日志，要求原文复述并改格式
  multi ：上一轮的完整文件作为"之前的回答"放进上下文，再提新修改，要求再输出完整文件
在服务器上运行（读 ~/src/llama.cpp 与 ~/work/qwen4 的源码和文档），输出 <目录>/agent_<类>_<i>.txt。
用法：make_agent_prompts.py <输出目录>
"""
import glob, os, re, sys

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
H = os.path.expanduser("~"); L = f"{H}/src/llama.cpp"; R = f"{H}/work/qwen4"
MAXL = 110   # 每个文件最多取多少行（控制输出长度在约 1500 token 以内）

def chunk(path, maxl=MAXL):
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    return "\n".join(lines[:maxl])

def funcs(code):
    py = re.findall(r"^\s*def ([A-Za-z_]\w*)\(", code, re.M)
    c = re.findall(r"^[A-Za-z_][\w:<>\*& ]*?\b([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?\{", code, re.M)
    return [f for f in (py or c) if f not in ("if", "for", "while", "switch", "return")]

def lang(path):
    return "python" if path.endswith(".py") else "cpp"

# 候选源文件：C/C++ 与 Python 混合，按名字排序保证可复现
cands = sorted(glob.glob(f"{L}/src/llama-*.cpp")) + sorted(glob.glob(f"{L}/gguf-py/gguf/*.py")) + \
        sorted(glob.glob(f"{R}/bench/*.py")) + sorted(glob.glob(f"{R}/engine/tools/*.cpp"))
picked = []
for p in cands:
    code = chunk(p)
    fs = funcs(code)
    if len(code.splitlines()) >= 60 and len(fs) >= 2:
        picked.append((p, code, fs))
step = max(1, len(picked) // 16)
picked = picked[::step][:16]
assert len(picked) >= 16, len(picked)

EDITS = [
    lambda f: f"Add a one-line comment directly above the definition of every function in this file, briefly describing what it does. Do not change anything else.",
    lambda f: f"Rename the function `{f[0]}` to `{f[0]}_v2` everywhere it appears in this file. Do not change anything else.",
    lambda f: f"At the start of the function `{f[1]}`, add input validation that rejects invalid arguments (an early return or an exception, matching the file's style). Do not change anything else.",
    lambda f: f"Add a debug log/print statement at the very beginning of the function `{f[0]}` that prints its name. Do not change anything else.",
]
TAIL = "\n\nOutput the complete modified file in a single code block and nothing else."

for i in range(8):
    p, code, fs = picked[i]
    rel = os.path.relpath(p, H)
    instr = EDITS[i % len(EDITS)](fs)
    txt = f"Here is the file `{rel}`:\n\n```{lang(p)}\n{code}\n```\n\n{instr}{TAIL}"
    open(f"{out}/agent_edit_{i}.txt", "w", encoding="utf-8").write(txt)

# 复述 / 重排：文档与日志
docs = sorted(glob.glob(f"{L}/docs/*.md")) + sorted(glob.glob(f"{R}/docs/M*.md"))
docs = [d for d in docs if len(open(d, encoding="utf-8", errors="ignore").read()) > 3000][::3][:5]
logs = [p for p in sorted(glob.glob(f"{H}/logs/*.log")) if os.path.getsize(p) > 2000][:3]
QUOTES = [
    "Reproduce the text above verbatim, but convert every bullet list into a numbered list. Do not change any other wording.",
    "Copy every line of the text above that contains a number, in the original order and with the original wording, and nothing else.",
    "Reproduce the text above verbatim, but put every heading in bold instead of using '#' markers. Do not change any other wording.",
]
for i in range(8):
    if i < len(docs):
        body = chunk(docs[i], 70); kind = f"document `{os.path.relpath(docs[i], H)}`"; ins = QUOTES[i % len(QUOTES)]
    else:
        lg = logs[(i - len(docs)) % max(1, len(logs))]
        body = chunk(lg, 60); kind = f"log file `{os.path.basename(lg)}`"
        ins = "Copy all lines of the log above that are not empty, in order, prefixing each with its line number like `12: `. Do not change the lines."
    open(f"{out}/agent_quote_{i}.txt", "w", encoding="utf-8").write(f"Here is the {kind}:\n\n```\n{body}\n```\n\n{ins}")

# 多轮：上一轮的完整文件 + 新修改
for i in range(8):
    p, code, fs = picked[8 + i]
    rel = os.path.relpath(p, H)
    first = EDITS[i % len(EDITS)](fs); second = EDITS[(i + 1) % len(EDITS)](fs[::-1])
    txt = (f"Here is the file `{rel}`:\n\n```{lang(p)}\n{code}\n```\n\n{first}{TAIL}\n\n"
           f"Your previous answer was:\n\n```{lang(p)}\n{code}\n```\n\n"
           f"Now, starting from your previous answer, also do this: {second}{TAIL}")
    open(f"{out}/agent_multi_{i}.txt", "w", encoding="utf-8").write(txt)

print("files:", [os.path.relpath(p, H) for p, _, _ in picked])
print("docs:", [os.path.relpath(d, H) for d in docs], "logs:", [os.path.basename(x) for x in logs])
