#!/usr/bin/env bash
# Strata 最新主线单路基准，参数取自 Strata #8058（单张 5090 最佳配置）：--spec 5 --spec-min-p 0.5 --pcie-frac 0，
# 另测 "draftvocab" 档：STRATA_HC_Q8=1 STRATA_SPEC_COST=1 --mtp-draft-vocab terminal/data/draft_vocab_en.bin。
# 每档整段持 GPU 锁、放在 56G 内存上限 scope 里（与 P1 训练共用 GPU / 64G 内存上限）。
# 用法: [ADAPT24=1] [AGENTFILES=a,b,...] bench/strata_main_bench.sh [UD-Q4_K_XL] [~/src/Strata-main] [arms...]   arms 默认: base draftvocab；ADAPT24=1 另测 24 条提示
set -uo pipefail
Q="${1:-UD-Q4_K_XL}"; TREE="${2:-$HOME/src/Strata-main}"; shift 2 2>/dev/null || true
ARMS=("${@:-base draftvocab}"); [ $# -eq 0 ] && ARMS=(base draftvocab)
HERE="$(cd "$(dirname "$0")" && pwd)"
q=$(echo "$Q" | tr 'A-Z' 'a-z' | tr -d '_-' | sed 's/^ud//')
SHARD1=$(ls "$HOME/models/Qwen4-35B-A3B-GGUF/$Q/"*00001-of-00002.gguf)
# 主线配方（docs/QWEN4_35B.md）：trunk GGUF + iq_pack 生成的 pack；--native/--native-dense-gguf 指向 trunk，--ple-gguf 指向 shard 2
O="$HOME/models/strata/main"
TRUNK="$O/trunk40-$q.gguf"
PACK="$O/pack-$q"
SHARD2=$(ls "$HOME/models/Qwen4-35B-A3B-GGUF/$Q/"*00002-of-00002.gguf)
MTP="$HOME/models/strata/mtp-rt"
PY="$HOME/venv/bin/python"
TAG="strata-main-$(cd "$TREE" && git rev-parse --short HEAD)-$Q"
mkdir -p "$HOME/logs" "$HERE/results"
mkcfg() {  # out, extra-args-json
  cat > "$1" <<EOF
{"exe": "$TREE/build-q4lite/strata",
 "args": ["--pack", "$PACK", "--native", "$TRUNK", "--native-dense-gguf", "$TRUNK", "--ple-gguf", "$SHARD2",
          "--expert-profile", "$PACK/expert-profile.bin",
          "--expert-cache", "auto", "--prefill", "auto", "--spec", "5", "--spec-min-p", "0.5",
          "--mtp", "$MTP", "--max-context", "131072", "--kv", "fp16", "--ple-io", "ram", "--pcie-frac", "0",
          "--conversation-cache-mib", "8192" $2],
 "cwd": "$TREE/terminal", "tokenizer": "$PACK/tokenizer", "model_name": "qwen4-35b-a3b"}
EOF
}
run() {  # arm
  local arm=$1 extra="" envs=""
  # nospec：运行配置写 "drafting": "off"（追加 --spec 0 不生效；直接删 --mtp 引擎起不来），测不投机的单步速度
  if [ "$arm" = draftvocab ] || [ "$arm" = dv_arch ] || [ "$arm" = dv_archx ]; then
    extra=", \"--mtp-draft-vocab\", \"$TREE/terminal/data/draft_vocab_en.bin\""
    envs="STRATA_HC_Q8=1 STRATA_SPEC_COST=1"
  fi
  # 12-12：Qwen4 架构套件（7db50583b 起，默认关）；dv_arch = 快速档 STRATA_Q4_ARCH=1，dv_archx = 精确档 STRATA_Q4_ARCH_EXACT=1
  [ "$arm" = dv_arch ] && envs="$envs STRATA_Q4_ARCH=1"
  [ "$arm" = dv_archx ] && envs="$envs STRATA_Q4_ARCH_EXACT=1"
  local cfg="$HOME/models/strata/$TAG-$arm.json"; mkcfg "$cfg" "$extra"
  if [ "$arm" = nospec ]; then "$PY" - "$cfg" <<'PYX'
import json, sys
c = json.load(open(sys.argv[1])); c["drafting"] = "off"; json.dump(c, open(sys.argv[1], "w"), indent=1)
PYX
  fi
  flock "$HOME/gpu.lock" systemd-run --user --scope -q -p MemoryMax=56G bash -c "
    cd '$TREE/terminal' && exec env $envs '$PY' -m serve.server --engine strata --config '$cfg' --port 18080 --no-api-key \
        > '$HOME/logs/$TAG-$arm.log' 2>&1 &   # exec：\$! 就是服务进程
    pid=\$!
    for _ in \$(seq 240); do curl -sf localhost:18080/health 2>/dev/null | grep -q '\"ready\": *true\|\"status\": *\"ok\"' && break; sleep 2; done
    sleep 3
    '$PY' '$HERE/server_decode.py' --url http://127.0.0.1:18080 --runs 5 --n 256 --tag '$TAG-$arm'
    [ -n \"${ADAPT24:-}\" ] && '$PY' '$HERE/server_decode.py' --url http://127.0.0.1:18080 --runs 1 --n 256 --set adapt --tag '$TAG-$arm'
    [ -n \"${AGENTFILES:-}\" ] && '$PY' '$HERE/server_decode.py' --url http://127.0.0.1:18080 --runs 1 --n 1024 --files '${AGENTFILES:-}' --tag '$TAG-$arm-agent'
    [ -n \"${LONGFILES:-}\" ] && '$PY' '$HERE/server_decode.py' --url http://127.0.0.1:18080 --runs 2 --n 256 --files '${LONGFILES:-}' --tag '$TAG-$arm'
    kill \$pid; wait \$pid 2>/dev/null; sleep 3
    pkill -f '[S]trata-main/build-q4lite/strata' ; sleep 2   # 引擎子进程兜底
    nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && echo 'WARN: GPU procs left'
  "
}
for a in "${ARMS[@]}"; do run "$a"; done
