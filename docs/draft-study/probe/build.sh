#!/usr/bin/env bash
# Build spec_probe out-of-tree against the existing ~/src/llama.cpp build (read-only use).
set -e
L=$HOME/src/llama.cpp
cd "$(dirname "$0")"
g++ -O2 -std=c++17 spec_probe.cpp -o spec_probe \
  -I$L/include -I$L/common -I$L/ggml/include -I$L/vendor \
  -L$L/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
echo built
