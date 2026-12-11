#!/usr/bin/env python3
"""Merge generation records into the data manifest (no text): data/meta.jsonl, with tokenizer hash.
usage: make_meta.py <out> <gen.jsonl>..."""
import json, sys, hashlib, os
_tp = os.path.expanduser("~/models/draft/Qwen4-35B-A3B-hfmeta-flat/tokenizer.json")
# hfmeta 目录已清理时沿用 P0/P1 记录里的哈希（同一 GGUF 词表）
tok_hash = hashlib.sha256(open(_tp, "rb").read()).hexdigest()[:16] if os.path.exists(_tp) else "acfb8b5f1aefe5b6"
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for p in sys.argv[2:]:
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            rec = {k: d[k] for k in ("id", "split", "cat", "lang", "family", "src", "license", "tmpl", "n_predict", "sampling", "seed",
                                    "n_cont", "stop", "truncated", "gen_np", "gen_tag", "prompt_n")}
            rec["tokenizer_sha"] = tok_hash
            rec["target"] = "UD-Q4_K_XL"
            rec["weight"] = 1.0
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
