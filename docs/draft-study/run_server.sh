#!/usr/bin/env bash
# llama-server end-to-end decode tok/s (bench/server_decode.py prompts: 1 code + 1 prose, 5 runs, greedy, 256 tok)
# usage: run_server.sh <tag> <bin_dir> <extra server args...>   (run under flock)
TAG=$1; BIN=$2; shift 2
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
$BIN/llama-server -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 32768 -np 1 --port 8090 --no-mmproj "$@" > res/server-$TAG.log 2>&1 &
pid=$!
for _ in $(seq 120); do curl -sf localhost:8090/health >/dev/null && break; sleep 2; done
~/venv/bin/python server_decode.py --url http://127.0.0.1:8090 --runs 5 --n 256 --tag $TAG
kill $pid; wait $pid 2>/dev/null
