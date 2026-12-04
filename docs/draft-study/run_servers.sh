#!/usr/bin/env bash
cd $HOME/draft-study
T=$HOME/draft-study/llama.cpp-tap/build/bin
D=$HOME/models/draft/Qwen4-35B-A3B-Dflash2-bf16.gguf
flock $HOME/gpu.lock ./run_server.sh raw $T
flock $HOME/gpu.lock ./run_server.sh mtp2 $T --spec-type draft-mtp --spec-draft-n-max 2
flock $HOME/gpu.lock ./run_server.sh df2-stocktap-n7 $T -md $D --spec-type draft-dflash2 --spec-draft-n-max 7
QWEN4_TAP=mixed flock $HOME/gpu.lock ./run_server.sh df2-mixed-n7 $T -md $D --spec-type draft-dflash2 --spec-draft-n-max 7
QWEN4_TAP=mixed flock $HOME/gpu.lock ./run_server.sh df2-mixed-n3 $T -md $D --spec-type draft-dflash2 --spec-draft-n-max 3
