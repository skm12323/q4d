#!/usr/bin/env bash
# CPU-only P1 data prep after generation: manifest, export inputs (duplicate EOS of P0 records stripped), dev shards.
set -u
cd $HOME/draft-train
PY=./venv/bin/python
$PY scripts/make_meta.py data/meta_p1.jsonl data/gen/train.jsonl data/gen/topup.jsonl data/gen/dev.jsonl data/gen/p1_train.jsonl data/gen/p1_dev.jsonl
$PY - <<'PY'
import json
def strip(d):
    t = d["cont"]
    if len(t) >= 2 and t[-1] == 248046 and t[-2] == 248046:
        d["cont"] = t[:-1]; d["n_cont"] = len(d["cont"])
    return d
with open("data/export_dev240.jsonl", "w", encoding="utf-8") as f:
    for p in ("data/gen/dev.jsonl", "data/gen/p1_dev.jsonl"):
        for l in open(p, encoding="utf-8"):
            f.write(json.dumps(strip(json.loads(l)), ensure_ascii=False) + "\n")
import shutil; shutil.copy("data/gen/p1_train.jsonl", "data/export_train_p1.jsonl")
PY
wc -l data/meta_p1.jsonl data/export_dev240.jsonl data/export_train_p1.jsonl
