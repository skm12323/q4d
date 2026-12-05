#!/usr/bin/env bash
# Run consecutive GPU windows of one kind until a stop condition holds (each window = one gpuwin.sh lease,
# gpuwin enforces the >=180 s gap). usage: loop.sh gen <max_windows> | loop.sh exp <in> <outdir> <max_windows>
set -u
cd $HOME/draft-train
kind=$1; shift
gen_left() { ./venv/bin/python - <<'PY'
import json,os
done=set()
for f in ("data/gen/p1_train.jsonl","data/gen/p1_dev.jsonl"):
    if os.path.exists(f):
        for l in open(f): done.add(json.loads(l)["id"])
P=[json.loads(l)["id"] for f in ("data/prompts/p1_train.jsonl","data/prompts/p1_dev.jsonl") for l in open(f)]
tok=sum(len(json.loads(l)["cont"]) for l in open("data/gen/p1_train.jsonl")) if os.path.exists("data/gen/p1_train.jsonl") else 0
left=len([p for p in P if p not in done])
print(left if tok + 320601 < int(os.environ.get("TARGET","2000000")) else 0)
PY
}
case $kind in
gen)
  for w in $(seq 1 $1); do
    left=$(gen_left); echo "$(date +%T) prompts left $left"; [ "$left" = 0 ] && break
    tag=g$(( $(ls res/p1g*.out 2>/dev/null | wc -l) + 1 ))
    bash scripts/gpuwin.sh p1$tag scripts/wgen.sh $tag > res/p1$tag.out 2>&1
    tail -3 res/p1$tag.out
  done;;
exp)
  IN=$1; OUT=$2; MAXW=$3
  for w in $(seq 1 $MAXW); do
    tag=e$(( $(ls res/p1e*.out 2>/dev/null | wc -l) + 1 ))
    bash scripts/gpuwin.sh p1$tag scripts/wexp.sh $IN $OUT > res/p1$tag.out 2>&1
    tail -2 res/p1$tag.out
    grep -q "nothing to do" res/p1$tag.out && break
    n=$(wc -l < $IN); d=$(wc -l < $OUT/index.jsonl); [ $d -ge $n ] && break
  done;;
esac
echo "loop $kind end"
