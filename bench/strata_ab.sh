#!/usr/bin/env bash
# Strata 二进制 A/B：同一配置，只换 exe。纯 decode 测速 + 输出一致性。
# 用法: bench/strata_ab.sh <base_cfg.json> <exeA> <exeB> <tag>
set -uo pipefail
CFG="$1"; A="$2"; B="$3"; TAG="$4"
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$HOME/venv/bin/python"
TREE=$(python3 -c "import json;print(json.load(open('$CFG'))['cwd'])")
for side in A B; do
  exe=$([ $side = A ] && echo "$A" || echo "$B")
  cfg="/tmp/ab_$side.json"
  python3 - "$CFG" "$exe" "$cfg" <<'EOF'
import json,sys; c=json.load(open(sys.argv[1])); c["exe"]=sys.argv[2]; c.pop("log",None); json.dump(c,open(sys.argv[3],"w"))
EOF
  (cd "$TREE" && exec "$PY" -m serve.server --engine strata --config "$cfg" --port 18080 --no-api-key > "$HOME/logs/ab_${TAG}_${side}.log" 2>&1) &
  pid=$!
  for _ in $(seq 180); do curl -sf localhost:18080/health 2>/dev/null | grep -q '"ready": *true\|"status": *"ok"' && break; sleep 2; done
  sleep 3
  "$PY" "$HERE/server_decode.py" --url http://127.0.0.1:18080 --runs 5 --n 256 --tag "ab-$TAG-$side"
  curl -s localhost:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Explain how a hash map handles collisions, with a short Python example."}],"max_tokens":200,"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"off"}' \
    | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content'])" > "/tmp/ab_out_$side.txt"
  kill $pid; wait $pid 2>/dev/null; sleep 5
done
[ -s /tmp/ab_out_A.txt ] && cmp -s /tmp/ab_out_A.txt /tmp/ab_out_B.txt && echo "OUTPUT IDENTICAL" || { echo "OUTPUT DIFFERS"; diff /tmp/ab_out_A.txt /tmp/ab_out_B.txt | head; }
