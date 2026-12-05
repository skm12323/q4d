#!/usr/bin/env bash
# NVFP4 vs UD-Q4_K_XL 同口径质量评测（llama.cpp llama-perplexity --kl-divergence）。
# 所有模型共用同一张 IQ4_NL PLE 表（UD-Q4_K_XL shard 2）；语料 ~/quality/{zh,en,code}.txt（各 ~24-30K token），ctx 2048。
# 阶段：prep（伪 shard3、变体构建）| ref（BF16 参考 logits）| eval <name>（对参考算 KLD/top-1/PPL）
# 变体：
#   q4kxl        现用 UD-Q4_K_XL
#   q4kxl_nv     UD-Q4_K_XL 的路由专家换成 RadixArk ModelOpt NVFP4（其余不变：只看专家格式）
#   basalt_rtn   BF16 -> 稠密 Q6_K、HC/输出头/嵌入 Q8_0、路由器/GDN α,β/indexer BF16、专家 NVFP4（llama.cpp 直接量化，未校准）
#   basalt_nv    同上，专家换成 RadixArk NVFP4（仿 Basalt pack）
# GPU 段持 ~/gpu.lock；重进程放 56G 内存 scope。
set -euo pipefail
L=$HOME/src/llama.cpp/build/bin
PY="env PYTHONPATH=$HOME/src/llama.cpp/gguf-py $HOME/draft-train/venv/bin/python"
T=$HOME/work/qwen4/tools
Q=$HOME/quality
UD=$HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL
UD1=$UD/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
UD2=$UD/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
BF=$HOME/models/bf16
BF1=$BF/Qwen4-35B-A3B-BF16-00001-of-00003.gguf
RX=$HOME/models/radixark-nvfp4
V=$HOME/models/qvariants
LANGS="zh en code"
scope() { systemd-run --user --scope -q -p MemoryMax=56G "$@"; }
mkdir -p "$V" "$Q/out"

model_of() {
  case $1 in
    bf16) echo "$BF1";;
    q4kxl) echo "$UD1";;
    q4kxl_nv) echo "$V/q4kxl_nv/$(basename "$UD1")";;
    basalt_rtn) echo "$V/basalt_rtn/basalt-00001-of-00003.gguf";;
    basalt_nv) echo "$V/basalt_nv/basalt-00001-of-00003.gguf";;
    basalt_q4k) echo "$V/basalt_q4k/basalt-00001-of-00003.gguf";;
  esac
}

prep() {
  # 1) BF16 的 shard 3 替身：IQ4_NL 表改写成 3 片里的第 3 片
  if [ ! -f "$BF/Qwen4-35B-A3B-BF16-00003-of-00003.gguf" ]; then
    tc=$($PY -c "
from gguf import GGUFReader
r=GGUFReader('$BF1')
print([f.parts[f.data[0]].tolist()[0] for f in r.fields.values() if f.name=='split.tensors.count'][0])")
    scope $PY $T/make_split_shard.py "$UD2" "$BF/Qwen4-35B-A3B-BF16-00003-of-00003.gguf" --no 2 --count 3 --tensors-count "$tc"
  fi
  # 2) q4kxl_nv：UD shard 1 换专家 + 链接 shard 2
  if [ ! -f "$(model_of q4kxl_nv)" ]; then
    scope $PY $T/nvfp4_repack.py --base "$UD1" --radix "$RX" --out-dir "$V/q4kxl_nv" --check
    ln -sf "$UD2" "$V/q4kxl_nv/$(basename "$UD2")"
  fi
  # 3) basalt_base：从 BF16 量化（--keep-split）。稠密 Q6_K；HC/输出头/嵌入 Q8_0；路由器/GDN α,β/indexer BF16；
  #    专家先用 Q8_0 占位（llama-quantize 不会算 NVFP4 的每张量尺度），下一步由 nvfp4_repack 换掉；PLE 表原样（IQ4_NL）
  if [ ! -f "$V/basalt_base/basalt-00001-of-00003.gguf" ]; then
    mkdir -p "$V/basalt_base"
    scope $L/llama-quantize --keep-split       --tensor-type "ffn_gate_exps=q8_0" --tensor-type "ffn_up_exps=q8_0" --tensor-type "ffn_down_exps=q8_0"       --tensor-type "hc_=q8_0" --tensor-type "ffn_gate_inp=bf16" --tensor-type "ssm_beta_alpha=bf16"       --tensor-type "indexer=bf16" --tensor-type "per_layer_token_embd=iq4_nl"       --output-tensor-type q8_0 --token-embedding-type q8_0       "$BF1" "$V/basalt_base/basalt.gguf" Q6_K
  fi
  # 4) basalt_nv：专家换成 RadixArk 校准 NVFP4；basalt_rtn：专家用 BF16 直接做未校准 NVFP4（ModelOpt max 标定）
  for vv in basalt_nv basalt_rtn; do
    [ -f "$(model_of $vv)" ] && continue
    extra=""; [ $vv = basalt_rtn ] && extra="--rtn-from $BF1 $BF/Qwen4-35B-A3B-BF16-00002-of-00003.gguf"
    # 专家分散在 shard 1、2（--keep-split），两片一起处理；shard 3 = PLE 表，链接过去
    scope $PY $T/nvfp4_repack.py --base "$V/basalt_base/basalt-00001-of-00003.gguf" "$V/basalt_base/basalt-00002-of-00003.gguf"       --radix "$RX" --out-dir "$V/$vv" --check $extra
    ln -sf "$V/basalt_base/basalt-00003-of-00003.gguf" "$V/$vv/"
  done
  # 5) basalt_q4k：与 basalt_base 相同，只是专家 Q4_K（无 imatrix）——与 NVFP4 同为 4.5 bit 的对照
  if [ ! -f "$(model_of basalt_q4k)" ]; then
    mkdir -p "$V/basalt_q4k"
    scope $L/llama-quantize --keep-split       --tensor-type "ffn_gate_exps=q4_k" --tensor-type "ffn_up_exps=q4_k" --tensor-type "ffn_down_exps=q4_k"       --tensor-type "hc_=q8_0" --tensor-type "ffn_gate_inp=bf16" --tensor-type "ssm_beta_alpha=bf16"       --tensor-type "indexer=bf16" --tensor-type "per_layer_token_embd=iq4_nl"       --output-tensor-type q8_0 --token-embedding-type q8_0       "$BF1" "$V/basalt_q4k/basalt.gguf" Q6_K
    # shard 3 = PLE 表的原样副本（11.5 GB），换成指向 BF16 伪 shard 3 的链接以省空间（内容逐字节相同，已 cmp 验证）
    rm -f "$V/basalt_q4k/basalt-00003-of-00003.gguf" && ln -s "$BF/Qwen4-35B-A3B-BF16-00003-of-00003.gguf" "$V/basalt_q4k/basalt-00003-of-00003.gguf"
  fi
  ls -la "$V"/*/
}

ref() {
  local ngl=${NGL:-22}
  for l in $LANGS; do
    [ -f "$Q/out/ref_$l.kld" ] && continue
    flock $HOME/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G $L/llama-perplexity -m "$BF1" -f "$Q/$l.txt" -c 2048 -b 2048 -ub 512 -fa on \
      -ngl "$ngl" -ot per_layer_token_embd=CPU --kl-divergence-base "$Q/out/ref_$l.kld" \
      > "$Q/out/ref_$l.log" 2>&1
    grep -E "Final estimate|PPL" "$Q/out/ref_$l.log" | tail -1
  done
}

evalm() {
  local name=$1 m; m=$(model_of "$name")
  for l in $LANGS; do
    flock $HOME/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G $L/llama-perplexity -m "$m" -f "$Q/$l.txt" -c 2048 -b 2048 -ub 512 -fa on \
      -ngl 99 -ot per_layer_token_embd=CPU --kl-divergence-base "$Q/out/ref_$l.kld" --kl-divergence \
      > "$Q/out/${name}_$l.log" 2>&1
    echo "== $name $l"; grep -E "Mean PPL\(Q\)|Mean PPL\(base\)|Mean    KLD|Mean KLD|Same top p|99.0%  KLD|Maximum KLD" "$Q/out/${name}_$l.log" | head -8
  done
}

case ${1:-} in
  prep) prep;;
  ref) ref;;
  eval) shift; for n in "$@"; do evalm "$n"; done;;
  *) echo "usage: $0 prep|ref|eval <names...>"; exit 1;;
esac
