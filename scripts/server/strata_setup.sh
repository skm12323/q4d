#!/usr/bin/env bash
# Strata 主线环境（新服务器）：克隆、MTP sidecar 下载、Python 依赖、sm_120 编译、trunk / pack / profile / mtp-rt。
# 日志 ~/logs/strata_setup.log，每步完成写 ~/logs/strata_setup.<step>.ok
set -uo pipefail
L=~/logs; mkdir -p $L; exec >> $L/strata_setup.log 2>&1
step() { echo "== $(date '+%F %T') $1"; }
ok() { touch $L/strata_setup.$1.ok; echo "-- ok $1"; }
TREE=~/src/Strata-main; O=~/models/strata/main; MSRC=~/models/strata/mtp-src; MTP=~/models/strata/mtp-rt
Q=UD-Q4_K_XL; q=q4kxl
G=~/models/Qwen4-35B-A3B-GGUF/$Q
PY=~/venv/bin/python
mkdir -p ~/src $O $MSRC

step clone
if [ ! -d $TREE/.git ]; then git clone https://github.com/Niko1221/Strata.git $TREE || { echo CLONE_FAIL; exit 1; }; fi
(cd $TREE && git log --oneline -1); ok clone

step mtp_download
F=$MSRC/mtp-Qwen4-35B-A3B-Q8_0.gguf
if [ ! -f $L/strata_setup.mtp_download.ok ]; then
  aria2c -x 16 -s 16 -c --file-allocation=none -d $MSRC -o mtp-Qwen4-35B-A3B-Q8_0.gguf \
    "https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" || { echo MTP_DL_FAIL; exit 1; }
  sz=$(stat -c %s $F); [ "$sz" = 2006805984 ] || { echo "MTP size mismatch $sz"; exit 1; }
fi
ok mtp_download

step pip
REQ=$(ls $TREE/terminal/requirements*.txt $TREE/requirements*.txt 2>/dev/null | head -3)
echo "requirements: $REQ"
for r in $REQ; do $PY -m pip install --retries 5 --timeout 60 -r $r || echo "PIP_FAIL $r"; done
$PY -m pip install --retries 5 --timeout 60 numpy gguf sentencepiece || echo PIP_FAIL_basic
ok pip

step build
cd $TREE
[ -f build-q4lite/build.ninja ] || cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc -DSTRATA_GEOMETRY=q4_lite
nice -n 10 cmake --build build-q4lite --target strata -j 8 || { echo BUILD_FAIL; exit 1; }
ok build

step trunk
cd $TREE/terminal
[ -f $O/trunk40-$q.gguf ] || nice -n 10 $PY tools/qwen4_split_gguf.py --gguf $G/Qwen4-35B-A3B-$Q-00001-of-00002.gguf --out $O/trunk40-$q.gguf || { echo TRUNK_FAIL; exit 1; }
ok trunk

step pack
[ -d $O/pack-$q ] || nice -n 10 $PY tools/iq_pack.py --gguf $O/trunk40-$q.gguf --out $O/pack-$q --compat-bf16 || { echo PACK_FAIL; exit 1; }
[ -f $O/pack-$q/expert-profile.bin ] || $PY tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out $O/pack-$q/expert-profile.bin || echo PROFILE_FAIL
ok pack

step mtp_rt
[ -d $MTP ] || nice -n 10 $PY tools/mtp_qwen4_rt.py --gguf $MSRC/mtp-Qwen4-35B-A3B-Q8_0.gguf --out $MTP || { echo MTPRT_FAIL; exit 1; }
ok mtp_rt
step done
