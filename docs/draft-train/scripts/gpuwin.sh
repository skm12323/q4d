#!/usr/bin/env bash
# gpuwin.sh <tag> <script> [args...]: run one GPU segment under a single flock lease with monitoring.
# - hard cap: timeout 14m (the script itself should finish by ~12-13 min)
# - logs lock wait/hold times to res/locklog.tsv, GPU memory + cgroup memory samples to res/<tag>.mon
set -u
TAG=$1; shift
cd $HOME/draft-train
mkdir -p res
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice
# courtesy gap: at least 180 s after our previous release so engine jobs can get in
if [ -f res/locklog.tsv ]; then
  last=$(tail -1 res/locklog.tsv | cut -f4); now=$(date +%s.%N)
  gap=$(echo "180 - ($now - $last)" | bc | cut -d. -f1)
  if [ -n "$gap" ] && [ "$gap" -gt 0 ] 2>/dev/null; then echo "gap wait ${gap}s"; sleep $gap; fi
fi
t_req=$(date +%s.%N)
flock $HOME/gpu.lock bash -c '
  TAG='"$TAG"'; CG='"$CG"'
  t_acq=$(date +%s.%N)
  ( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d " ") $(cat $CG/memory.current) $(grep -E "^(anon|file) " $CG/memory.stat | awk "{printf \"%s \", \$2}")"; sleep 1; done ) > res/$TAG.mon 2>/dev/null &
  MON=$!
  timeout --signal=TERM --kill-after=30 14m "$@"
  rc=$?
  kill $MON 2>/dev/null; wait $MON 2>/dev/null
  # make sure no GPU process of ours is left
  for i in $(seq 30); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && break; sleep 1; done
  t_rel=$(date +%s.%N)
  echo -e "$TAG\t'"$t_req"'\t$t_acq\t$t_rel\trc=$rc\tgpu_procs_left=$n" >> res/locklog.tsv
' _ "$@"
