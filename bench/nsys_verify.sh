#!/usr/bin/env bash
# 无 PDL 的 nsys 剖析：主机投机循环（含 T=1 参考解码 graph 与验证 T=d+1 graph），按 graph 发射分组输出各 kernel 中位耗时。
# 用法：bench/nsys_verify.sh <d> <输出前缀> [kernel 名过滤正则]
set -u
d=${1:-2}; out=${2:-/tmp/nv}; filt=${3:-.}
N=/usr/local/cuda-13.0/bin/nsys
M=${M:-~/models/mtp-ft/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
C="Write a Python function that parses an ISO-8601 duration string like P3DT4H5M into total seconds. Include docstring and handle invalid input with ValueError. Output only the code."
flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=56G env Q4D_NO_PDL=1 Q4D_NO_GPULOOP=1 Q4D_SUBVOCAB=engine/data/sub64k_p1.i32 \
  $N profile -t cuda --cuda-graph-trace=node -o $out -f true --export sqlite engine/build/q4d_spec $M 128 $d "$C" > $out.log 2>&1
grep -o "SPEC == GREEDY\|MISMATCH" $out.log | head -1
python3 - "$out.sqlite" "$filt" <<'PY'
import sqlite3,re,sys,statistics as S
from collections import defaultdict
db=sqlite3.connect(sys.argv[1]); rx=re.compile(sys.argv[2]); strs=dict(db.execute("select id,value from StringIds"))
L=defaultdict(list)
for cid,s,e,n,gx,bx in db.execute("select correlationId,start,end,demangledName,gridX,blockX from CUPTI_ACTIVITY_KIND_KERNEL where graphNodeId is not null"):
    nm=strs[n]
    if "q4d" in nm: L[cid].append((e-s,nm,gx,bx))
G=defaultdict(list)
for v in L.values():
    if len(v)>=500: G[len(v)].append(v)
for nk,ls in sorted(G.items()):
    if len(ls)<3: continue
    agg=defaultdict(list); tot=[]
    for v in ls:
        c=defaultdict(lambda:[0,0]); tot.append(sum(x[0] for x in v))
        for d,nm,gx,bx in v:
            k=re.sub(r"\(.*","",nm.replace("void ",""))[:56]+" g%d b%d"%(gx,bx); c[k][0]+=d; c[k][1]+=1
        for k,x in c.items(): agg[k].append(x)
    print("== %d kernels, %d launches, kernel sum %.0f us"%(nk,len(ls),S.median(tot)/1e3))
    for k,v in sorted(agg.items(),key=lambda kv:-S.median(x[0] for x in kv[1])):
        if rx.search(k): print("%7.0f us n=%3d %s"%(S.median(x[0] for x in v)/1e3,v[0][1],k))
PY
