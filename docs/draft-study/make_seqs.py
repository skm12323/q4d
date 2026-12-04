#!/usr/bin/env python3
"""Build seqs.txt for router_dump: '<pid> <cat> <n_prompt> prompt_ids... gen_ids...'.
usage: make_seqs.py prompts.jsonl probe_log.jsonl out.txt  (needs llama-tokenize)"""
import json, subprocess, sys, os, tempfile
L = os.path.expanduser("~/src/llama.cpp/build/bin/llama-tokenize")
M = sys.argv[4] if len(sys.argv) > 4 else None
prompts = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1], encoding="utf-8")}
gen = {}
for l in open(sys.argv[2], encoding="utf-8"):
    d = json.loads(l)
    if d.get("sum"):
        continue
    gen.setdefault(d["pid"], []).extend(d["tgt"])
with open(sys.argv[3], "w") as fo:
    for pid, p in prompts.items():
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt", encoding="utf-8") as tf:
            tf.write(p["text"])
        out = subprocess.run([L, "-m", M, "-f", tf.name, "--ids", "--log-disable"], capture_output=True, text=True).stdout
        ids = json.loads(out.strip().splitlines()[-1])
        ids = ids[:-1]  # spec_probe keeps the last prompt token as id_last; it is re-fed as the first verify row
        g = [ids_last for ids_last in [json.loads(out.strip().splitlines()[-1])[-1]]] + gen[pid]
        fo.write(f"{pid} {p['cat']} {len(ids)} " + " ".join(map(str, ids + g)) + "\n")
