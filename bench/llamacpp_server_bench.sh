#!/usr/bin/env bash
# llama-server 单路 decode：不开 MTP / MTP 深度 1 / 深度 2，统一用 bench/server_decode.py 测。
# 用法: [MODEL=shard1.gguf SUFFIX=-ft ARMS="raw mtp1 mtp2 mtp3" ADAPT24=1] bench/llamacpp_server_bench.sh <quant_dir_name>
set -uo pipefail
Q="${1:-UD-Q4_K_XL}"
HERE="$(cd "$(dirname "$0")" && pwd)"
M=${MODEL:-$(ls "$HOME/models/Qwen4-35B-A3B-GGUF/$Q/"*00001-of-00002.gguf)}
SUF=${SUFFIX:-}
BIN="$HOME/src/llama.cpp/build/bin"
PY="$HOME/venv/bin/python"
run() {  # tag, extra args...
  local tag="$1"; shift
  "$BIN/llama-server" -m "$M" -fa on -ngl 999 -ot per_layer_token_embd=CPU -c ${CTX:-32768} -np 1 \
      --port 8080 --no-mmproj "$@" > "$HOME/logs/llama-server-$tag.log" 2>&1 &
  local pid=$!
  for _ in $(seq 120); do curl -sf localhost:8080/health >/dev/null && break; sleep 2; done
  "$PY" "$HERE/server_decode.py" --url http://127.0.0.1:8080 --runs 5 --n 256 --tag "llamacpp-$Q$SUF-$tag"
  [ -n "${ADAPT24:-}" ] && "$PY" "$HERE/server_decode.py" --url http://127.0.0.1:8080 --runs 1 --n 256 --set adapt --tag "llamacpp-$Q$SUF-$tag"
  [ -n "${LONGFILES:-}" ] && "$PY" "$HERE/server_decode.py" --url http://127.0.0.1:8080 --runs 2 --n 256 --files "$LONGFILES" --tag "llamacpp-$Q$SUF-$tag"
  kill $pid; wait $pid 2>/dev/null
}
ARMS=${ARMS:-"raw mtp1 mtp2"}
for a in $ARMS; do
  case $a in
    raw) run raw ;;
    mtp*) run "$a" --spec-type draft-mtp --spec-draft-n-max "${a#mtp}" ;;
  esac
done
