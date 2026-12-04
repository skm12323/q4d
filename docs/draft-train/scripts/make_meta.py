#!/usr/bin/env python3
"""Merge generation records into the data manifest (no text): data/meta.jsonl, with tokenizer hash.
usage: make_meta.py <out> <gen.jsonl>..."""
import json, sys, hashlib, os
tok_hash = hashlib.sha256(open(os.path.expanduser("~/models/draft/Qwen4-35B-A3B-hfmeta-flat/tokenizer.json"), "rb").read()).hexdigest()[:16]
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
