#!/usr/bin/env bash
# MTP-FT2 evaluation window: chained greedy replay d=5 (engine-style) on dev240 and held-out code, with top-1 probs
# (reliability tables) and the engine cost-model replay (mtp_sim.py).  usage: wmeval2.sh <tag> name=weights[@subids] ...
set -u
cd $HOME/draft-train
TAG=$1; shift
SC="systemd-run --user --scope -q -p MemoryMax=56G"
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
for nw in "$@"; do
  n=${nw%%=*}; ws=${nw#*=}; w=${ws%@*}; SUBA=""; [ "$ws" != "$w" ] && SUBA="--sub ${ws#*@}"
  [ -f res/me2_${TAG}_${n}_code.stats.json ] && continue
  [ $(el) -gt 560 ] && { echo "time budget hit before $n"; break; }
  $SC ./venv/bin/python tools/mtp_eval.py --nd 5 --cats data/meta_p1.jsonl $SUBA --feats feats/mtp_dev240 --weights $w \
    --out res/me2_${TAG}_${n}_dev > res/me2_${TAG}_${n}_dev.log 2>&1; echo "$n dev rc=$? t=$(el)"
  $SC ./venv/bin/python tools/mtp_eval.py --nd 5 --cats data/meta_p1.jsonl $SUBA --feats feats/mtp_train_p1 --ids data/mtp_code_eval.ids \
    --weights $w --out res/me2_${TAG}_${n}_code > res/me2_${TAG}_${n}_code.log 2>&1; echo "$n code rc=$? t=$(el)"
done
echo "wmeval2 end t=$(el)"
