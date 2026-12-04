#!/usr/bin/env bash
# window 7: interruption test (run C = run B config, SIGKILL mid-run, resume) + llama.cpp probe of the trained draft (GGUF)
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PY=./venv/bin/python
ARGS="--feats feats/train --meta data/meta.jsonl --sub data/sub32k.npy --out runs/C_resume --mode joint --lr 1e-5 --deterministic --ckpt-every-sec 60"
timeout -s KILL ${KILL_AT:-150} $PY tools/train.py $ARGS --max-sec 600 > res/train_C_part1.log 2>&1
echo "C part1 rc=$? (137=SIGKILL) t=$(el)"; grep -E "^step|ckpt" res/train_C_part1.log | tail -3; ls -la runs/C_resume/
$PY tools/train.py $ARGS --max-sec 420 > res/train_C_part2.log 2>&1
echo "C part2 rc=$? t=$(el)"; grep -E "^start|^exit" res/train_C_part2.log
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
if [ -f gguf/B_joint_bf16.gguf ] && [ $(el) -lt 600 ]; then
  QWEN4_TAP=mixed PROBE_OUT=res/probe_B_mixed_n7.jsonl $HOME/draft-study/probe/spec_probe_tap -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU \
    -c 8192 -b 2048 -ub 512 -np 1 --temp 0 --top-k 1 -n 256 --file $HOME/draft-study/prompts.jsonl \
    -md gguf/B_joint_bf16.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 > res/probe_B_mixed_n7.log 2>&1
  echo "probe B rc=$? t=$(el)"
fi
echo "w7 end t=$(el)"
