#!/usr/bin/env python3
"""Self-distillation generation client for llama-server (/completion, return_tokens).
Resumable: prompts whose id is already in --out are skipped. Stops issuing new requests after --max-sec and
waits for in-flight ones (each request is a complete unit).
usage: gen.py --url URL --prompts P.jsonl --out O.jsonl --np N [--max-sec S] [--limit K] [--offset J] [--tag T]
"""
import argparse, json, time, threading, queue, os, sys
import requests

EOS_ID = 248046


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--max-sec", type=float, default=1e9)
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    P = [json.loads(l) for l in open(a.prompts, encoding="utf-8")][a.offset:]
    P = [p for p in P if p["id"] not in done][: a.limit]
    q = queue.Queue()
    for p in P:
        q.put(p)
    lock = threading.Lock()
    fo = open(a.out, "a", encoding="utf-8")
    t0 = time.time()
    stats = {"n": 0, "tok": 0, "eos": 0}

    def worker():
        s = requests.Session()
        while True:
            if time.time() - t0 > a.max_sec:
                return
            try:
                p = q.get_nowait()
            except queue.Empty:
                return
            body = {"prompt": p["text"], "n_predict": p["n_predict"], "cache_prompt": False, "return_tokens": True,
                    "stream": False}
            if p["sampling"] == "greedy":
                body.update({"temperature": 0.0, "top_k": 1})
            else:
                body.update({"temperature": 0.7, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "seed": p["seed"]})
            ts = time.time()
            r = s.post(a.url + "/completion", json=body, timeout=1800).json()
            toks = list(r["tokens"])
            stop = r.get("stop_type", "?")
            if stop == "eos" and (not toks or toks[-1] != EOS_ID):
                toks.append(EOS_ID)   # the server already returns the EOG token; only append if missing
            rec = {k: p[k] for k in p if k != "text"}
            rec.update({"text": p["text"], "cont": toks, "n_cont": len(toks), "stop": stop, "truncated": stop == "limit",
                        "t_req": round(time.time() - ts, 3), "gen_np": a.np, "gen_tag": a.tag,
                        "prompt_n": r.get("timings", {}).get("prompt_n"), "out_text": r.get("content", "")})
            with lock:
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
                stats["n"] += 1; stats["tok"] += len(toks); stats["eos"] += stop == "eos"

    th = [threading.Thread(target=worker) for _ in range(a.np)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    dt = time.time() - t0
    print(json.dumps({"tag": a.tag, "np": a.np, "n_req": stats["n"], "tokens": stats["tok"], "eos": stats["eos"], "wall_s": round(dt, 2),
                      "agg_tok_s": round(stats["tok"] / max(dt, 1e-9), 1), "remaining": q.qsize()}))


if __name__ == "__main__":
    main()
