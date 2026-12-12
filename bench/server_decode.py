#!/usr/bin/env python3
"""对任意 OpenAI 兼容服务（llama-server / strata --serve / 自研引擎）测单路 decode 速度。

贪心、关闭思考，固定 code / prose 两类提示，每类重复 N 次。
优先读服务端返回的 timings.predicted_per_second（llama.cpp 与 Strata 都提供），否则用客户端计时。
用法: python bench/server_decode.py --url http://127.0.0.1:8080 --runs 5 --n 256 --tag llamacpp-q4-mtp2
"""
import argparse, json, os, statistics, time, urllib.request, pathlib, datetime

THINK = os.environ.get("BENCH_THINK") == "1"   # 12-12：开思考模式测速（默认关）

PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M' into total seconds. "
            "Include docstring and handle invalid input with ValueError. Output only the code.",
    "prose": "Write a calm, descriptive paragraph about a harbour town at dusk: the light on the water, "
             "the boats coming in, and the sounds of the evening. About 250 words.",
    "zh": "用三段话介绍一下江南水乡的春天。",
}


def one(url, prompt, n):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n, "temperature": 0, "top_k": 1, "stream": False,
        "chat_template_kwargs": {"enable_thinking": THINK},
        "reasoning_effort": "medium" if THINK else "off",
    }
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    dt = time.perf_counter() - t0
    tim = r.get("timings") or {}
    ntok = tim.get("predicted_n") or r.get("usage", {}).get("completion_tokens", 0)
    tps = tim.get("predicted_per_second") or (ntok / dt if dt else 0)
    extra = {k: tim[k] for k in ("draft_n", "draft_n_accepted") if k in tim}
    return tps, ntok, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--files", default="", help="长提示：逗号分隔的文件路径（每个文件 = 一条提示），每条按 runs 次取中位数")
    ap.add_argument("--set", default="std", choices=["std", "adapt"],
                    help="std = 3 条固定提示；adapt = bench/prompts/adapt_{code,prose,zh}.txt 的 24 条（每类按总 token / 总时间汇总）")
    a = ap.parse_args()
    one(a.url, "Say hi.", 8)  # warm-up
    res = {}
    if a.files:
        for f in a.files.split(","):
            p = open(f, encoding="utf-8").read()
            xs = [one(a.url, p, a.n) for _ in range(a.runs)]
            med = statistics.median(x[0] for x in xs)
            name = pathlib.Path(f).stem
            res[name] = {"median_tps": med, "runs": [x[0] for x in xs], "ntok": statistics.median(x[1] for x in xs)}
            print(f"{name:10s} median {med:7.1f} tok/s  " + " ".join(f"{x[0]:.1f}" for x in xs))
        # 按文件名前缀聚类（agent_edit_0 -> agent_edit）：总 token / 总时间，与 bench/agent24.sh 同口径
        cls = {}
        for name, r in res.items():
            k = name.rsplit("_", 1)[0]
            if r["median_tps"]: cls.setdefault(k, []).append((r["ntok"], r["ntok"] / r["median_tps"]))
        for k, v in cls.items():
            if len(v) > 1:
                agg = sum(n for n, _ in v) / sum(t for _, t in v)
                res["agg_" + k] = agg
                print(f"{k:12s} agg {agg:7.1f} tok/s  ({len(v)} prompts, {sum(n for n, _ in v):.0f} tokens)")
        out = pathlib.Path(__file__).parent / "results" / f"{datetime.date.today()}-{a.tag}-long.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"tag": a.tag, "n": a.n, "results": res}, indent=1))
        print("saved", out)
        return
    if a.set == "adapt":
        for cls in ("code", "prose", "zh"):
            ps = [l.strip() for l in open(pathlib.Path(__file__).parent / "prompts" / f"adapt_{cls}.txt", encoding="utf-8") if l.strip()]
            per = []
            for p in ps:
                xs = [one(a.url, p, a.n) for _ in range(a.runs)]
                per.append((statistics.median(x[0] for x in xs), statistics.median(x[1] for x in xs)))
            agg = sum(n for _, n in per) / sum(n / t for t, n in per if t)
            res[cls] = {"agg_tps": agg, "per_prompt": per}
            print(f"{cls:6s} agg {agg:7.1f} tok/s  " + " ".join(f"{t:.1f}" for t, _ in per))
        out = pathlib.Path(__file__).parent / "results" / f"{datetime.date.today()}-{a.tag}-adapt24.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"tag": a.tag, "url": a.url, "n": a.n, "set": "adapt24", "results": res}, indent=1))
        print("saved", out)
        return
    for name, p in PROMPTS.items():
        xs = []
        for _ in range(a.runs):
            tps, ntok, extra = one(a.url, p, a.n)
            xs.append({"tps": tps, "n": ntok, **extra})
        med = statistics.median(x["tps"] for x in xs)
        res[name] = {"median_tps": med, "runs": xs}
        print(f"{name:6s} median {med:7.1f} tok/s  " + " ".join(f"{x['tps']:.1f}" for x in xs))
    out = pathlib.Path(__file__).parent / "results" / f"{datetime.date.today()}-{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": a.tag, "url": a.url, "n": a.n, "results": res}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
