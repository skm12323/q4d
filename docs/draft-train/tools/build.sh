#!/usr/bin/env bash
# Build out-of-tree tools against the private tap-fixed llama.cpp copy (read-only use).
set -e
L=$HOME/draft-study/llama.cpp-tap
cd "$(dirname "$0")"
for t in "$@"; do
g++ -O2 -std=c++17 $t.cpp -o $t \
  -I$L/include -I$L/common -I$L/ggml/include -I$L/vendor \
  -L$L/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
echo built $t
done
