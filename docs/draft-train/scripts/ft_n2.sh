#!/usr/bin/env bash
# MTP 第二轮微调（N2）夜间链（无人值守）：生成智能体 / 代码数据 -> 导出标签与 h_nextn -> 训练两组 -> 打补丁 -> 引擎基准。
# 每步写 ~/logs/ft_n2.log，完成留 ~/logs/ft_n2.<step>.ok（可续跑）；某步失败即停（FAIL 行）。
# 数据配方：N2 新数据（智能体 edit 420 / quote 180 / multi 180，代码 300）+ P1 散文回放约 35% + P1 智能体 / 代码全部。
#   N2a：从 N1（现默认 mtp-newft）继续；N2b：从未微调的新 MTP 起步。配方同 R2A（K=5，1,1,1,0.8,0.5，lr 5e-5，一轮）。
set -u
L=~/logs/ft_n2.log; mkdir -p ~/logs; exec >> $L 2>&1
step() { echo "== $(date '+%F %T') $1"; }
ok() { touch ~/logs/ft_n2.$1.ok; echo "-- ok $1"; }
fail() { echo "FAIL $1"; date '+%F %T'; exit 1; }
done_() { [ -f ~/logs/ft_n2.$1.ok ]; }
DT=~/draft-train; PY=$DT/venv/bin/python; PYC=$PY   # draft-study 的 venv 已删；draft-train venv 有 requests
G1=~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
cd $DT; mkdir -p data/gen feats runs res

# 1. 生成（llama-server np16 -bs，每段 ≤ 640 s，可续跑）
cat > scripts/wgen_n2.sh <<'EOS'
#!/usr/bin/env bash
set -u
cd $HOME/draft-train
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
PYC=$HOME/draft-train/venv/bin/python
SC="systemd-run --user --scope -q -p MemoryMax=56G"
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
SRV=$HOME/src/llama.cpp/build/bin/llama-server   # tap 副本没编 server；生成只需主线 server
$SC $SRV -m $M -fa on -ngl 999 -ot per_layer_token_embd=CPU -c 32768 -np 16 --port 8091 --no-mmproj -bs > res/srv_n2_$1.log 2>&1 &
SP=$!
for _ in $(seq 120); do curl -sf localhost:8091/health >/dev/null && break; sleep 1; done
rem=$(( 640 - $(el) ))
$PYC scripts/gen.py --prompts data/prompts/n2_train.jsonl --out data/gen/n2_train.jsonl --np 16 --max-sec $rem --tag np16bs_n2_$1
kill $SP 2>/dev/null; wait $SP 2>/dev/null
echo "wgen_n2 end t=$(el) rc=0"
EOS
chmod +x scripts/wgen_n2.sh
step gen
if ! done_ gen; then
  for w in $(seq 1 10); do
    n=$(wc -l < data/gen/n2_train.jsonl 2>/dev/null || echo 0)
    [ "$n" -ge $(wc -l < data/prompts/n2_train.jsonl) ] && break
    bash scripts/gpuwin.sh n2gen_$w scripts/wgen_n2.sh $w | tail -2
  done
  n=$(wc -l < data/gen/n2_train.jsonl); echo "generated $n"
  [ "$n" -ge 1000 ] || fail gen
  ok gen
fi

# 2. 准备：导出输入、meta、排除表（散文只留约 35%，留出代码评估集照旧排除）
step prep
if ! done_ prep; then
  $PY - <<'PY' || exit 1
import json, random
def strip(d):
    t = d["cont"]
    if len(t) >= 2 and t[-1] == 248046 and t[-2] == 248046:
        d["cont"] = t[:-1]; d["n_cont"] = len(d["cont"])
    return d
n = 0
with open("data/export_train_n2.jsonl", "w", encoding="utf-8") as f:
    for l in open("data/gen/n2_train.jsonl", encoding="utf-8"):
        d = strip(json.loads(l))
        if d.get("prompt_n", 0) + d.get("n_cont", 0) > 2040: continue   # 导出上下文 2048
        f.write(json.dumps(d, ensure_ascii=False) + "\n"); n += 1
print("export n2", n)
rng = random.Random(7)
excl = set(l.strip() for l in open("data/mtp_code_eval.ids") if l.strip())
for l in open("data/meta_p1.jsonl", encoding="utf-8"):
    m = json.loads(l)
    if m.get("split") == "train" and str(m.get("cat", "")).startswith("prose") and rng.random() > 0.35: excl.add(m["id"])
open("data/n2_exclude.ids", "w").write("\n".join(sorted(excl)) + "\n")
print("excluded", len(excl))
PY
  $PY scripts/make_meta.py data/meta_n2only.jsonl data/gen/n2_train.jsonl || fail meta
  cat data/meta_p1.jsonl data/meta_n2only.jsonl > data/meta_n2.jsonl
  ok prep
fi

# 3. 标签（预填充 argmax）与 h_nextn 导出
step labels
if ! done_ labels; then
  for w in $(seq 1 12); do
    out=$(bash scripts/gpuwin.sh n2exp_$w scripts/wexp.sh data/export_train_n2.jsonl feats/train_n2 640 2>&1); echo "$out" | tail -2
    echo "$out" | grep -q "nothing to do" && break
    echo "$out" | grep -q "rc=0" || fail labels
  done
  ok labels
fi
cat > scripts/wmexp_n2.sh <<'EOS'
#!/usr/bin/env bash
set -u
cd $HOME/draft-train
SC="systemd-run --user --scope -q -p MemoryMax=56G"
M=$(ls $HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-00002.gguf)
IN=feats/train_n2/index.jsonl; OUT=feats/mtp_train_n2; mkdir -p $OUT
START=$(./venv/bin/python -c "
import json,os
p='$OUT/index.jsonl'
print(max([json.loads(l)['i'] for l in open(p)], default=-1)+1 if os.path.exists(p) else 0)")
N=$(wc -l < $IN); [ $START -ge $N ] && { echo "nothing to do"; exit 0; }
EXP_NEXTN=1 EXP_IN=$IN EXP_OUT=$OUT EXP_START=$START EXP_MAX_SEC=640 $SC tools/nextn_export -m $M -fa on -ngl 999 \
  -ot per_layer_token_embd=CPU -c 2048 -b 2048 -ub 512 > res/exp_mtp_train_n2_$START.log 2>&1
echo "rc=$?"; tail -1 res/exp_mtp_train_n2_$START.log | cut -c1-160
EOS
chmod +x scripts/wmexp_n2.sh
step nextn
if ! done_ nextn; then
  for w in $(seq 1 12); do
    out=$(bash scripts/gpuwin.sh n2nx_$w scripts/wmexp_n2.sh 2>&1); echo "$out" | tail -2
    echo "$out" | grep -q "nothing to do" && break
    echo "$out" | grep -q "rc=0" || fail nextn
  done
  n1=$(wc -l < feats/train_n2/index.jsonl); m1=$(wc -l < feats/mtp_train_n2/index.jsonl)
  echo "nextn $m1/$n1"; [ "$m1" -ge "$n1" ] || fail nextn_count
  ok nextn
fi

# 4. 训练两组（每段 ≤ 700 s，可续跑）
cat > scripts/wmtrain_n2.sh <<'EOS'
#!/usr/bin/env bash
set -u
cd $HOME/draft-train
RUN=$1; INIT=$2; LR=$3; MAXS=${4:-700}
systemd-run --user --scope -q -p MemoryMax=56G --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ./venv/bin/python tools/mtp_train.py --feats feats/mtp_train_p1,feats/mtp_train_n2 --labels feats/train_p1,feats/train_n2 \
  --meta data/meta_n2.jsonl --init $INIT --out runs/$RUN --exclude data/n2_exclude.ids \
  --eval-feats feats/mtp_dev240 --eval-labels feats/dev240 --eval-every 24 --eval-seqs 60 --K 5 --wk 1,1,1,0.8,0.5 \
  --lr $LR --max-sec $MAXS >> res/mtrain_$RUN.log 2>&1
echo "train $RUN rc=$?"; grep -E "^(start|exit|eval|ckpt)" res/mtrain_$RUN.log | tail -5 | cut -c1-250
EOS
chmod +x scripts/wmtrain_n2.sh
for spec in "N2a runs/N1_full/final.pt" "N2b mtp/mtp_new_q8.pt"; do
  set -- $spec; RUN=$1; INIT=$2
  step train_$RUN
  if ! done_ train_$RUN; then
    for w in $(seq 1 14); do
      [ -f runs/$RUN/final.pt ] && break
      out=$(bash scripts/gpuwin.sh n2tr_${RUN}_$w scripts/wmtrain_n2.sh $RUN $INIT 5e-5 700 2>&1); echo "$out" | tail -4
      echo "$out" | grep -q "rc=0" || fail train_${RUN}_w$w
    done
    [ -f runs/$RUN/final.pt ] || fail train_${RUN}_final
    ok train_$RUN
  fi
  # 5. 打补丁到独立模型目录
  D=~/models/mtp-$(echo $RUN | tr A-Z a-z)
  step patch_$RUN
  if ! done_ patch_$RUN; then
    mkdir -p $D
    cp $G1 $D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
    ln -sf ~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf $D/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
    systemd-run --user --scope -q -p MemoryMax=56G $PY tools/mtp_requant.py runs/$RUN/final.pt $G1 --deq-out mtp/${RUN}_rq.pt \
       --patch $D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf > res/n2_patch_$RUN.log 2>&1 || fail patch_$RUN
    tail -2 res/n2_patch_$RUN.log
    ok patch_$RUN
  fi
done

# 6. 引擎基准：N2a / N2b / 现默认 newft（同一夜重测），智能体三类 + 24 条
step eval
cd ~/work/qwen4 && git pull -q && cmake --build engine/build -j 10 --target q4d_spec > ~/logs/ft_n2_build.log 2>&1 || fail engine_build
O=/data/qwen4/ft-n2-eval; mkdir -p $O; : > $O/sum.txt
git log --oneline -1 > $O/commit.txt
for m in n2a n2b newft; do
  export M=~/models/mtp-$m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
  bash bench/agent24.sh /tmp/agentp $O/agent_$m 1024 engine/build/q4d_spec > $O/agent_$m.txt 2>&1
  rm -f $O/agent_$m/*.log
  bash bench/adapt24.sh 5 engine/build/q4d_spec > $O/adapt_$m.txt 2>&1
  echo "== $m" >> $O/sum.txt; tail -3 $O/agent_$m.txt >> $O/sum.txt; tail -3 $O/adapt_$m.txt >> $O/sum.txt
done
cat $O/sum.txt
cd ~/work/qwen4 && bash scripts/backup_results.sh > /dev/null 2>&1
ok eval
step done
