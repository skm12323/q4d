#!/usr/bin/env python3
# 按时间顺序把 Q4D_VERIFY_BENCH 的 graph 发射切成每个 T 一段（每个 T 先 1 次捕获后 reps 次），输出各类 kernel 中位耗时。
# 用法：vbench_split.py <sqlite> <reps> [kernel 名正则：单独列出匹配的 kernel]
import sqlite3,re,sys,statistics as S
from collections import defaultdict
db=sqlite3.connect(sys.argv[1]); reps=int(sys.argv[2]); detail=sys.argv[3] if len(sys.argv)>3 else None
strs=dict(db.execute("select id,value from StringIds"))
L=defaultdict(list); first={}
for cid,s,e,n in db.execute("select correlationId,start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL where graphNodeId is not null order by start"):
    L[cid].append((e-s,strs[n])); first.setdefault(cid,s)
launches=[L[c] for c in sorted(L,key=lambda c:first[c]) if len(L[c])>=300]
# 去掉捕获段：前 13 次（T=1..13 各一次）
launches=launches[13:]
cats=[("exp_grp","k_expert_gemv_deep_groups"),("exp_v","k_expert_gemv"),("router","gate_router|router"),("swiglu","swiglu"),
      ("hc_comb","hc_combine"),("gdn","gdn"),("idx","idx_|qsa"),("gemv2","k_gemv2"),("hc_split","hc_split|split_kernel"),("up_mix","up_mix|upmix")]
for T in range(1,14):
    ch=launches[(T-1)*reps:T*reps]
    if len(ch)<reps: break
    c=defaultdict(list); dd=defaultdict(list)
    for v in ch:
        d=defaultdict(int); e=defaultdict(int)
        for t,nm in v:
            k="other"
            for cn,rx in cats:
                if re.search(rx,nm): k=cn; break
            d[k]+=t
            if detail and re.search(detail,nm): e[re.sub(r"\(.*","",nm.replace("void ",""))[:70]]+=t
        for k in [cn for cn,_ in cats]+["other"]: c[k].append(d.get(k,0))
        for k in e: dd[k].append(e[k])
    tot=S.median([sum(x[0] for x in v) for v in ch])/1e3
    print("T %2d total %6.0f | "%(T,tot)+" ".join("%s %.0f"%(k,S.median(c[k])/1e3) for k in c if S.median(c[k])>0))
    for k in sorted(dd,key=lambda k:-S.median(dd[k])): print("      %6.0f %s"%(S.median(dd[k])/1e3,k))
