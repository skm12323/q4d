#!/usr/bin/env bash
# MTP-FT final evaluation: chained greedy replay (engine-exact drafting, d=3) on dev240 and the held-out code slice
# for name=weights pairs; KL(ref||x) for pairs given as KL=<ref>:<name>=<weights>.  usage: wmeval.sh <tag> name=w ...
set -u
cd $HOME/draft-train
TAG=$1; shift
SC="systemd-run --user --scope -q -p MemoryMax=56G"
E="$SC ./venv/bin/python tools/mtp_eval.py --nd 3 --cats data/meta_p1.jsonl"
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
for nw in "$@"; do
  KLREF=""
  case $nw in KL=*) x=${nw#KL=}; KLREF="--kl-ref ${x%%:*}"; nw=${x#*:};; esac
  n=${nw%%=*}; w=${nw#*=}
  [ $(el) -gt 660 ] && { echo "time budget hit before $n"; break; }
  $E --feats feats/mtp_dev240 --weights $w $KLREF --out res/me_${TAG}_${n}_dev > res/me_${TAG}_${n}_dev.log 2>&1; echo "$n dev rc=$? t=$(el)"
  $E --feats feats/mtp_train_p1 --ids data/mtp_code_eval.ids --weights $w $KLREF --out res/me_${TAG}_${n}_code > res/me_${TAG}_${n}_code.log 2>&1; echo "$n code rc=$? t=$(el)"
done
echo "wmeval end t=$(el)"
