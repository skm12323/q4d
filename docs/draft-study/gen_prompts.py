#!/usr/bin/env python3
"""Render the draft-study prompt set with the Qwen4 chat template (thinking off) -> prompts.jsonl.
usage: python gen_prompts.py <chat_template.jinja> <out.jsonl> [think]   (think: reasoning_effort=high, cat prefixed think_)
"""
import json, sys
import jinja2

PROSE_EN = [
    "Write a calm, descriptive paragraph about a harbour town at dusk: the light on the water, "
    "the boats coming in, and the sounds of the evening. About 250 words.",
    "Write the opening of a short story about an old clockmaker who discovers that one of his clocks runs backwards.",
    "Write a heartfelt letter from a grandmother to her grandson who is leaving home for university.",
    "Write a persuasive essay arguing that cities should devote more space to public parks.",
    "Describe, in flowing prose, a long train journey through the mountains in winter.",
    "Write a blog post reflecting on what the author learned from a year of learning to play the piano as an adult.",
    "Write a short biography-style narrative of a fictional lighthouse keeper on a remote island in the 1890s.",
    "Explain to a curious teenager, in friendly prose without bullet points, why the sky is blue and sunsets are red.",
]
PROSE_ZH = [
    "写一段散文，描写江南小镇的春雨：青石板路、乌篷船、屋檐下的燕子。大约300字。",
    "写一个短篇故事的开头：一个快递员在深夜送件时，发现收件地址是一座废弃多年的老宅。",
    "以“父亲的自行车”为题，写一篇回忆性散文。",
    "写一篇议论文，谈谈年轻人为什么应该培养阅读纸质书的习惯。",
    "用生动的语言介绍一下北京胡同里的四季生活。",
    "给十年后的自己写一封信，谈谈现在的困惑与期待。",
]
CODE = [
    "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M' into total seconds. "
    "Include docstring and handle invalid input with ValueError. Output only the code.",
    "Implement an LRU cache class in C++ with get and put in O(1). Output only the code.",
    "Write a TypeScript React component that renders a paginated table of users fetched from /api/users.",
    "Write a Rust function that reads a CSV file and returns the sum of a numeric column given by name, with proper error handling.",
    "Write a bash script that finds all files larger than 100MB under a directory and prints them sorted by size.",
    "Write a SQL query and schema for tracking orders, customers and products, then a query for the top 5 customers by revenue last month.",
]
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search_web", "description": "Search the web and return the top results.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command in the workspace and return stdout/stderr.",
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
]
AGENT = [
    [{"role": "user", "content": "What's the weather in Paris, Tokyo and New York right now? Use celsius."}],
    [{"role": "user", "content": "The tests in this repo are failing. Find out why: look at the test runner output and the relevant source files, then propose a fix."}],
    [{"role": "user", "content": "Find recent papers on speculative decoding for mixture-of-experts models and summarize the three most relevant."}],
    [{"role": "user", "content": "Read config/settings.yaml and tell me which database the app uses."},
     {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "config/settings.yaml"}}}]},
     {"role": "tool", "tool_call_id": "c1", "content": "app:\n  name: shop\n  debug: false\ndatabase:\n  engine: postgresql\n  host: db.internal\n  port: 5432\n  name: shop_prod\n  pool_size: 20\ncache:\n  engine: redis\n  host: cache.internal\n"}],
    [{"role": "user", "content": "List the Python files in src/ and count the lines in each, then tell me which module is the largest and what it seems to do."},
     {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": {"cmd": "wc -l src/*.py"}}}]},
     {"role": "tool", "tool_call_id": "c1", "content": "   120 src/cli.py\n   845 src/engine.py\n    64 src/__init__.py\n   310 src/io_utils.py\n   1339 total"}],
]


def main():
    tpl = jinja2.Environment(loader=jinja2.BaseLoader(), trim_blocks=False).from_string(open(sys.argv[1], encoding="utf-8").read().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", ""))
    def raise_exception(m):
        raise RuntimeError(m)
    out = open(sys.argv[2], "w", encoding="utf-8")
    think = len(sys.argv) > 3 and sys.argv[3] == "think"
    def emit(pid, cat, msgs, tools=None):
        kw = {"reasoning_effort": "high"} if think else {"enable_thinking": False}
        if think:
            cat = "think_" + cat
        text = tpl.render(messages=msgs, tools=tools, add_generation_prompt=True,
                          raise_exception=raise_exception, **kw)
        out.write(json.dumps({"id": pid, "cat": cat, "text": text}, ensure_ascii=False) + "\n")
    for i, p in enumerate(PROSE_EN): emit(f"pe{i}", "prose_en", [{"role": "user", "content": p}])
    for i, p in enumerate(PROSE_ZH): emit(f"pz{i}", "prose_zh", [{"role": "user", "content": p}])
    for i, p in enumerate(CODE): emit(f"c{i}", "code", [{"role": "user", "content": p}])
    for i, m in enumerate(AGENT): emit(f"a{i}", "agent", m, TOOLS)
    out.close()


if __name__ == "__main__":
    main()
