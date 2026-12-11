#!/usr/bin/env bash
# 固定窗口验证（Q4D_VERIFY_BENCH）的 nsys 剖析：按 graph 发射的 kernel 数分组（每个 T 一组），输出各类 kernel 中位耗时。
# 用法：bench/nsys_vbench.sh <输出前缀> [reps]
set -u
out=${1:-/tmp/vb}; reps=${2:-20}
N=/usr/local/cuda-13.0/bin/nsys
M=${M:-~/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
C="Write a Python function that parses an ISO-8601 duration string like P3DT4H5M into total seconds. Include docstring and handle invalid input with ValueError. Output only the code."
flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_NO_PDL=1 Q4D_VERIFY_BENCH=$reps ${EXTRA_ENV:-} \
  $N profile -t cuda --cuda-graph-trace=node -o $out -f true --export sqlite engine/build/q4d_spec $M 64 5 "$C" > $out.log 2>&1
grep verify_bench $out.log
python3 - "$out.sqlite" <<'PY'
import sqlite3,re,sys,statistics as S
from collections import defaultdict
db=sqlite3.connect(sys.argv[1]); strs=dict(db.execute("select id,value from StringIds"))
L=defaultdict(list)
for cid,s,e,n in db.execute("select correlationId,start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL where graphNodeId is not null order by start"):
    L[cid].append((e-s,strs[n]))
G=defaultdict(list)
for v in L.values():
    if len(v)>=300: G[len(v)].append(v)
cats=[("expert_groups","k_expert_gemv_deep_groups"),("expert_deep","k_expert_gemv_deep<"),("expert_v",r"k_expert_gemv<"),
      ("router","gate_router|router"),("swiglu","swiglu"),("hc_combine","hc_combine"),("gdn","gdn"),("idx","idx_|qsa"),
      ("gemv2","k_gemv2"),("hc_split","hc_split|split_kernel"),("up_mix","up_mix|upmix")]
for nk,ls in sorted(G.items()):
    if len(ls)<5: continue
    tot=[sum(x[0] for x in v) for v in ls]
    c=defaultdict(list)
    for v in ls:
        d=defaultdict(int)
        for t,nm in v:
            k="other"
            for cn,rx in cats:
                if re.search(rx,nm): k=cn; break
            d[k]+=t
        for k in set(list(d)+[cn for cn,_ in cats]): c[k].append(d.get(k,0))
    line=" ".join("%s %.0f"%(k,S.median(c[k])/1e3) for k in sorted(c,key=lambda k:-S.median(c[k])) if S.median(c[k])>0)
    print("nk %d n %d total %.0f us | %s"%(nk,len(ls),S.median(tot)/1e3,line))
PY
