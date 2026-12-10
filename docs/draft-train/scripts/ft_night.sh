#!/usr/bin/env bash
# Overnight, unattended: fine-tune Qwen's 2026-12-07 MTP (R2A recipe), then requant/patch and evaluate.
# Every step logs to ~/logs/ft_night.log and leaves ~/logs/ft_night.<step>.ok; a failed step stops the chain (FAIL line).
set -u
L=~/logs/ft_night.log; mkdir -p ~/logs; exec >> $L 2>&1
step() { echo "== $(date '+%F %T') $1"; }
ok() { touch ~/logs/ft_night.$1.ok; echo "-- ok $1"; }
fail() { echo "FAIL $1"; date '+%F %T'; exit 1; }
done_() { [ -f ~/logs/ft_night.$1.ok ]; }
DT=~/draft-train; TAP=~/draft-study/llama.cpp-tap; PY=$DT/venv/bin/python
G1=~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
SIDE=~/models/strata/mtp-src/mtp-Qwen4-35B-A3B-Q8_0.gguf

step wait
until [ -f ~/logs/torch_cuda.ok ]; do sleep 30; done
until [ -f /tmp/d5main/DONE ]; do sleep 30; done
$PY -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.version.cuda)" || fail torch
ok wait

step tap_build
if ! done_ tap_build; then
  cd $TAP
  [ -f build/build.ninja ] || cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc -DLLAMA_CURL=OFF > ~/logs/ft_tap_cmake.log 2>&1 || fail tap_cmake
  nice -n 5 cmake --build build -j 10 --target llama llama-common ggml > ~/logs/ft_tap_build.log 2>&1 || fail tap_build
  cd $DT/tools && bash build.sh feat_export nextn_export || fail tools_build
  ok tap_build
fi

cd $DT; mkdir -p feats runs mtp shared res
step shared
if ! done_ shared; then
  systemd-run --user --scope -q -p MemoryMax=56G $PY scripts/dequant_shared.py $G1 shared > res/ft_shared.log 2>&1 || fail shared
  ls shared/token_embd.pt shared/output.pt || fail shared_files
  ok shared
fi

step init
if ! done_ init; then
  systemd-run --user --scope -q -p MemoryMax=56G $PY tools/mtp_weights.py $SIDE mtp/mtp_new_q8.pt > res/ft_init.log 2>&1 || fail init
  ok init
fi

# label features (teacher-forced prefill + argmax), resumable windows; venv path used by wexp/wmexp2 is ./venv (= $DT/venv)
step labels
if ! done_ labels; then
  for pair in "data/export_dev240.jsonl feats/dev240" "data/export_train_p1.jsonl feats/train_p1"; do
    set -- $pair
    for w in $(seq 1 12); do
      out=$(bash scripts/gpuwin.sh ftexp_$(basename $2)_$w scripts/wexp.sh $1 $2 640 2>&1); echo "$out" | tail -2
      echo "$out" | grep -q "nothing to do" && break
      echo "$out" | grep -q "rc=0" || fail labels_$2
    done
  done
  ok labels
fi

step nextn
if ! done_ nextn; then
  for w in $(seq 1 12); do
    out=$(bash scripts/gpuwin.sh ftnx_$w scripts/wmexp2.sh 2>&1); echo "$out" | tail -3
    n1=$(wc -l < feats/dev240/index.jsonl); m1=$(wc -l < feats/mtp_dev240/index.jsonl 2>/dev/null || echo 0)
    n2=$(wc -l < feats/train_p1/index.jsonl); m2=$(wc -l < feats/mtp_train_p1/index.jsonl 2>/dev/null || echo 0)
    echo "nextn progress dev $m1/$n1 train $m2/$n2"
    [ "$m1" -ge "$n1" ] && [ "$m2" -ge "$n2" ] && break
  done
  [ "$m2" -ge "$n2" ] || fail nextn
  ok nextn
fi

# training windows: R2A recipe (K=5 self-rollout, weights 1,1,1,0.8,0.5, lr 5e-5, full-vocab head), init = new MTP
cat > scripts/wmtrain_new.sh <<'EOS'
#!/usr/bin/env bash
set -u
cd $HOME/draft-train
RUN=$1; LR=$2; MAXS=${3:-700}
systemd-run --user --scope -q -p MemoryMax=56G --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ./venv/bin/python tools/mtp_train.py --feats feats/mtp_train_p1 --labels feats/train_p1 \
  --meta data/meta_p1.jsonl --init mtp/mtp_new_q8.pt --out runs/$RUN --exclude data/mtp_code_eval.ids \
  --eval-feats feats/mtp_dev240 --eval-labels feats/dev240 --eval-every 24 --eval-seqs 60 --K 5 --wk 1,1,1,0.8,0.5 \
  --lr $LR --max-sec $MAXS >> res/mtrain_$RUN.log 2>&1
echo "train $RUN rc=$?"; grep -E "^(start|exit|eval|ckpt)" res/mtrain_$RUN.log | tail -5 | cut -c1-250
EOS
chmod +x scripts/wmtrain_new.sh
step train
RUN=N1_full
if ! done_ train; then
  for w in $(seq 1 12); do
    [ -f runs/$RUN/final.pt ] && break
    out=$(bash scripts/gpuwin.sh ft_${RUN}_$w scripts/wmtrain_new.sh $RUN 5e-5 700 2>&1); echo "$out" | tail -4
    echo "$out" | grep -q "rc=0" || fail train_w$w
  done
  [ -f runs/$RUN/final.pt ] || fail train_final
  ok train
fi

step patch
D=~/models/mtp-newft
if ! done_ patch; then
  mkdir -p $D
  cp $G1 $D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
  ln -sf ~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf $D/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  systemd-run --user --scope -q -p MemoryMax=56G $PY tools/mtp_requant.py runs/$RUN/final.pt $G1 --deq-out mtp/N1_rq.pt \
     --patch $D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf > res/ft_patch.log 2>&1 || fail patch
  tail -2 res/ft_patch.log
  ok patch
fi

step eval
cd ~/work/qwen4
O=/tmp/ft_eval; mkdir -p $O; : > $O/sum.txt
for m in newft new ft2; do
  case $m in newft) MM=~/models/mtp-newft;; new) MM=~/models/mtp-new;; ft2) MM=~/models/mtp-ft2;; esac
  export M=$MM/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
  CLASSES="edit quote multi" bash bench/agent24.sh /tmp/agentp $O/agent_$m 1024 engine/build/q4d_spec > $O/agent_$m.txt 2>&1
  bash bench/adapt24.sh 5 engine/build/q4d_spec > $O/adapt_$m.txt 2>&1
  echo "== $m" >> $O/sum.txt; tail -3 $O/agent_$m.txt >> $O/sum.txt; tail -3 $O/adapt_$m.txt >> $O/sum.txt
done
cat $O/sum.txt
ok eval
step done
