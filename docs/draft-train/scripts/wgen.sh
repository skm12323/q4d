#!/usr/bin/env bash
# P1 generation window: llama-server np16 + backend sampling (-bs), the fastest stable P0 setting (487 tok/s).
# Dev top-up first (p1_dev, resumable), then the train pool (p1_train, resumable). Heavy processes run inside a
# systemd user scope with MemoryMax=56G. Stops issuing requests at GEN_SEC, then drains in-flight ones.
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PYC=$HOME/draft-study/venv/bin/python
SC="systemd-run --user --scope -q -p MemoryMax=56G"
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
SRV=$HOME/draft-study/llama.cpp-tap/build/bin/llama-server
TAG=${1:-g}
$SC $SRV -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 32768 -np 16 --port 8091 --no-mmproj -bs > res/srv_p1_$TAG.log 2>&1 &
SP=$!
for _ in $(seq 120); do curl -sf localhost:8091/health >/dev/null && break; sleep 1; done
echo "server up t=$(el)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
GEN_SEC=${GEN_SEC:-640}
rem=$(( GEN_SEC - $(el) ))
$PYC scripts/gen.py --prompts data/prompts/p1_dev.jsonl --out data/gen/p1_dev.jsonl --np 16 --max-sec $rem --tag np16bs_$TAG
rem=$(( GEN_SEC - $(el) ))
[ $rem -gt 30 ] && $PYC scripts/gen.py --prompts data/prompts/p1_train.jsonl --out data/gen/p1_train.jsonl --np 16 --max-sec $rem --tag np16bs_$TAG
kill $SP 2>/dev/null; wait $SP 2>/dev/null
echo "server stopped t=$(el)"
echo "wgen end t=$(el)"
