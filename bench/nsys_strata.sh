#!/usr/bin/env bash
# 在 nsys 会话里启动 Strata 服务，只在一次 decode 请求期间采集。
# 用法: bench/nsys_strata.sh <cfg.json> <out_name> [n_tokens]
set -uo pipefail
CFG="$1"; OUT="$2"; N="${3:-128}"
NSYS=/usr/local/cuda-13.0/bin/nsys
TREE=$(python3 -c "import json,sys;print(json.load(open('$CFG'))['cwd'])")
cd "$TREE"
$NSYS launch --session-new=strata_prof -t cuda,nvtx --cuda-graph-trace=node --trace-fork-before-exec=true \
  "$HOME/venv/bin/python" -m serve.server --engine strata --config "$CFG" --port 18080 --no-api-key \
  > "$HOME/logs/nsys_$OUT.server.log" 2>&1 &
for _ in $(seq 180); do curl -sf localhost:18080/health 2>/dev/null | grep -q '"ready": *true\|"status": *"ok"' && break; sleep 2; done
req() { curl -s localhost:18080/v1/chat/completions -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Write a calm paragraph about a harbour town at dusk.\"}],\"max_tokens\":$1,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},\"reasoning_effort\":\"off\"}" ; }
req 16 > /dev/null; req 16 > /dev/null
$NSYS start --session=strata_prof -o "$HOME/work/profiles/$OUT" -f true
req "$N" | python3 -c "import json,sys;r=json.load(sys.stdin);t=r.get('timings',{});print('tokens',t.get('predicted_n'),'tok/s',t.get('predicted_per_second'))"
$NSYS stop --session=strata_prof
$NSYS shutdown --session=strata_prof --kill sigterm 2>/dev/null || true
