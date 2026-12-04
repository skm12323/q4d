#!/usr/bin/env bash
# Strata（zb-stack 或 pr7774 构建）单路基准：raw 与 MTP 两种配置。
# 和 #7785 同参数，但 conversation cache 降到 8 GiB（64 GiB 内存上限；单路测 decode 用不到）。
# 用法: bench/strata_bench.sh <quant_dir_name> [strata_tree]   例: UD-IQ3_XXS ~/src/Strata-zb
set -uo pipefail
Q="${1:-UD-Q4_K_XL}"; TREE="${2:-$HOME/src/Strata-zb}"
HERE="$(cd "$(dirname "$0")" && pwd)"
q=$(echo "$Q" | tr 'A-Z' 'a-z' | tr -d '_-' | sed 's/^ud//')
SHARD1=$(ls "$HOME/models/Qwen4-35B-A3B-GGUF/$Q/"*00001-of-00002.gguf)
PACK="$HOME/models/strata/pack-$q"
MTP="$HOME/models/strata/mtp-rt"
PY="$HOME/venv/bin/python"
TAG="strata-$(basename "$TREE")-$Q"
mkcfg() {  # out, extra args json fragment
  cat > "$1" <<EOF
{"exe": "$TREE/build-q4lite/strata",
 "args": ["--pack", "$PACK", "--native", "$SHARD1", "--expert-profile", "$PACK/expert-profile.bin",
          "--expert-cache", "auto", "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5" $2,
          "--max-context", "131072", "--kv", "fp16", "--ple-io", "ram", "--pcie-frac", "0.35",
          "--conversation-cache-mib", "8192"],
 "cwd": "$TREE/terminal", "tokenizer": "$PACK/tokenizer", "model_name": "qwen4-35b-a3b"}
EOF
}
run() {  # name, extra
  local cfg="$HOME/models/strata/$TAG-$1.json"; mkcfg "$cfg" "$2"
  (cd "$TREE/terminal" && exec "$PY" -m serve.server --engine strata --config "$cfg" --port 18080 --no-api-key \
      > "$HOME/logs/$TAG-$1.log" 2>&1) &
  local pid=$!
  for _ in $(seq 180); do curl -sf localhost:18080/health 2>/dev/null | grep -q '"ready": *true\|"status": *"ok"' && break; sleep 2; done
  sleep 3
  "$PY" "$HERE/server_decode.py" --url http://127.0.0.1:18080 --runs 5 --n 256 --tag "$TAG-$1"
  (cd "$TREE/terminal" && "$PY" tools/strata_bench.py --url http://127.0.0.1:18080 --runs 3 \
      > "$HERE/results/$(date +%F)-$TAG-$1-strata_bench.txt" 2>&1)
  kill $pid; wait $pid 2>/dev/null; sleep 5
}
run raw ""
run mtp ", \"--mtp\", \"$MTP\""
