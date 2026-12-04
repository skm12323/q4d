#!/usr/bin/env bash
# 机器空闲时顺序跑完全部基线（避免互相抢 CPU）。
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
G="$HOME/models/Qwen4-35B-A3B-GGUF"
if [ ! -f "$HOME/models/strata/pack-q4kxl/expert-profile.bin" ]; then
  (cd "$HOME/src/Strata-zb" && "$HOME/venv/bin/python" terminal/tools/iq_pack.py \
      --gguf "$G/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" --out "$HOME/models/strata/pack-q4kxl" --compat-bf16)
  (cd "$HOME/src/Strata" && "$HOME/venv/bin/python" terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 \
      --out "$HOME/models/strata/pack-q4kxl/expert-profile.bin")
fi
bash "$HERE/llamacpp_bench.sh" UD-Q4_K_XL
bash "$HERE/llamacpp_server_bench.sh" UD-Q4_K_XL
bash "$HERE/llamacpp_server_bench.sh" UD-IQ3_XXS
bash "$HERE/strata_bench.sh" UD-Q4_K_XL
echo ALL_DONE
