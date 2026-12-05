#!/usr/bin/env bash
# P1 sub-vocabulary sweep: replay the ORIGINAL draft on dev240 with full vocab and each sub-vocab, BF16 and simulated Q8.
set -u
cd $HOME/draft-train
SC="systemd-run --user --scope -q -p MemoryMax=56G"
R="$SC ./venv/bin/python tools/replay.py --cats data/meta_p1.jsonl --feats feats/dev240"
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
for q in "" "--q8"; do
  t=${q:+_q8}
  $R $q --out res/p1sub_full$t > /dev/null 2>&1; echo "full$t rc=$? t=$(el)"
  for s in 32k 48k 64k 96k eng96kz p0_32k; do
    [ $(el) -gt 700 ] && break
    $R $q --sub data/sub_p1_$s.npy --out res/p1sub_$s$t > /dev/null 2>&1; echo "$s$t rc=$? t=$(el)"
  done
done
echo "wsub end t=$(el)"
