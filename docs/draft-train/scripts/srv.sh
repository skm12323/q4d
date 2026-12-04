# helpers for llama-server windows (sourced)
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
SRV=$HOME/draft-study/llama.cpp-tap/build/bin/llama-server
srv_start() {  # srv_start <np> <ctx> <log> [extra args]
  local np=$1 c=$2 lg=$3; shift 3
  $SRV -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c $c -np $np --port 8091 --no-mmproj "$@" > $lg 2>&1 &
  SRV_PID=$!
  for _ in $(seq 180); do curl -sf localhost:8091/health >/dev/null && return 0; sleep 1; done
  return 1
}
srv_stop() { kill $SRV_PID 2>/dev/null; wait $SRV_PID 2>/dev/null; }
