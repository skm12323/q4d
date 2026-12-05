#!/usr/bin/env bash
# P1 final evaluation: chain replay on dev240 and its 3 shards for the original head and the trained checkpoints,
# with the selected sub-vocab, BF16 and simulated Q8.  usage: wfinal.sh <tag> <name=weights> ...
set -u
cd $HOME/draft-train
TAG=$1; shift
SUB=${SUB:-data/sub_p1_sel.npy}
SC="systemd-run --user --scope -q -p MemoryMax=56G"
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
for q in "" "--q8"; do
  for nw in "$@"; do
    n=${nw%%=*}; w=${nw#*=}
    [ $(el) -gt 690 ] && { echo "time budget hit"; break 2; }
    for d in dev240 dev240_s0 dev240_s1 dev240_s2; do
      [ -n "$q" ] && [ $d != dev240 ] && continue
      $SC ./venv/bin/python tools/replay.py --cats data/meta_p1.jsonl --feats feats/$d --sub $SUB $q ${w:+--weights $w} \
        --out res/fin_${TAG}_${n}_${d}${q:+_q8} > /dev/null 2>&1
      echo "$n $d $q rc=$? t=$(el)"
    done
  done
done
echo "wfinal end t=$(el)"
