#!/usr/bin/env python3
"""P0 category top-up (agent with tool results, code), same template/tooling as gen_prompts_p0.py, ids u####.
usage: gen_prompts_topup.py <chat_template.jinja> <out.jsonl>"""
import json, sys, random
import jinja2
sys.path.insert(0, __import__("os").path.dirname(__file__))
from gen_prompts_p0 import TOOLS, CODE_LANGS

R = random.Random(777)
RESULTS = [
    ("run_shell", {"cmd": "pytest -q"}, "....F..F.\nFAILED tests/test_parse.py::test_empty_input - IndexError: list index out of range\nFAILED tests/test_io.py::test_unicode_path - UnicodeEncodeError: 'ascii' codec can't encode character\n2 failed, 7 passed in 1.84s",
     ("测试为什么失败？怎么修？", "Why are the tests failing and how do I fix them?")),
    ("read_file", {"path": "Makefile"}, "CC=gcc\nCFLAGS=-O2 -Wall\nall: app\napp: main.o util.o\n\t$(CC) -o app main.o util.o -lm\nclean:\n\trm -f *.o app\n",
     ("解释一下这个 Makefile，并说明怎么加一个 debug 目标。", "Explain this Makefile and how to add a debug target.")),
    ("search_web", {"query": "urban heat island mitigation", "k": 4}, "1. Cool roofs lower surface temperatures by up to 30C (city report)\n2. Street trees and evapotranspiration: a review\n3. Reflective pavements: benefits and glare trade-offs\n4. Case study: green corridors in a dense city",
     ("根据这些结果，写一段关于缓解城市热岛效应的总结。", "Write a short summary of how cities can reduce urban heat islands, based on these results.")),
    ("get_weather", {"city": "Harbin", "unit": "c"}, "{\"city\": \"Harbin\", \"temp_c\": -18, \"condition\": \"clear\", \"wind_kph\": 22}",
     ("哈尔滨现在这个天气出门要注意什么？", "What should I wear in Harbin right now?")),
    ("run_shell", {"cmd": "git log --oneline -5"}, "a1c9e2f fix: handle empty config\n77b02d1 feat: add retry to uploader\n3f10c8a refactor: split io module\n9e4d221 docs: update README\n0c5a7b3 chore: bump deps",
     ("帮我根据最近的提交写一段发布说明。", "Draft release notes from these recent commits.")),
    ("read_file", {"path": "data/sales.csv"}, "month,region,revenue\n2026-07,north,120\n2026-07,south,95\n2026-08,north,132\n2026-08,south,101\n2026-09,north,128\n2026-09,south,117\n",
     ("分析一下这份销售数据的趋势。", "Analyse the trend in this sales data.")),
    ("run_shell", {"cmd": "free -h && uptime"}, "              total   used   free  shared  buff/cache  available\nMem:           31Gi   27Gi  1.2Gi   0.4Gi       2.8Gi      3.1Gi\n 14:02:11 up 41 days,  load average: 7.92, 7.40, 6.85",
     ("这台机器的状态正常吗？给点建议。", "Is this machine healthy? Any advice?")),
    ("search_web", {"query": "history of the printing press", "k": 3}, "1. Movable type in Song-dynasty China (Bi Sheng)\n2. Gutenberg's press and the spread of literacy in Europe\n3. How printing changed science and religion",
     ("用几段话讲讲印刷术的历史和影响。", "Tell me, in a few paragraphs, the history and impact of the printing press.")),
]
STYLE = {"zh": ["", " 请详细一点。", " 分点之外也给一段总结。"], "en": ["", " Please be thorough.", " Finish with a short paragraph of advice."]}
CODE_TASKS2 = [("implement a min-heap priority queue", "实现一个最小堆优先队列"),
               ("tokenize a simple arithmetic expression and evaluate it", "对简单算术表达式做词法分析并求值"),
               ("write a function that checks whether a string is a valid palindrome ignoring punctuation", "判断字符串忽略标点后是否为回文"),
               ("compute moving averages over a stream of numbers", "对数据流计算滑动平均"),
               ("serialize and deserialize a binary tree", "实现二叉树的序列化与反序列化")]


def main():
    src = open(sys.argv[1], encoding="utf-8").read().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    tpl = jinja2.Environment(loader=jinja2.BaseLoader()).from_string(src)
    def raise_exception(m):
        raise RuntimeError(m)
    recs = []
    for fn, args, res, (qz, qe) in RESULTS:
        for lang, q in (("zh", qz), ("en", qe)):
            for st in STYLE[lang]:
                msgs = [{"role": "user", "content": q + st},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": fn, "arguments": args}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": res}]
                recs.append(("agent", lang, f"agent_{lang}_result2", msgs, TOOLS, 512))
    for en, zh in CODE_TASKS2:
        for j, lg in enumerate(R.sample(CODE_LANGS, 3)):
            if j < 2:
                recs.append(("code", "zh", "code_zh", [{"role": "user", "content": f"用 {lg} 实现：{zh}。给出完整代码和简要说明。"}], None, 512))
            else:
                recs.append(("code", "en", "code_en", [{"role": "user", "content": f"In {lg}, {en}. Give complete code and a brief explanation."}], None, 512))
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        for i, (cat, lang, fam, msgs, tools, npred) in enumerate(recs):
            text = tpl.render(messages=msgs, tools=tools, add_generation_prompt=True, raise_exception=raise_exception, enable_thinking=False)
            f.write(json.dumps({"split": "train", "cat": cat, "lang": lang, "family": fam, "src": "p0-original", "license": "team-original",
                                "tmpl": "p0-v1", "n_predict": npred, "text": text, "id": f"u{i:04d}", "sampling": "greedy", "seed": 0},
                               ensure_ascii=False) + "\n")
    print(len(recs))


if __name__ == "__main__":
    main()
