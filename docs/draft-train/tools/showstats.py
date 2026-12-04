#!/usr/bin/env python3
"""Print replay stats files: showstats.py res/rp_*.stats.json"""
import json, sys
for p in sys.argv[1:]:
    r = json.load(open(p))
    print("==", p, {k: r[k] for k in ("t_replay", "peak_mem_gb") if k in r})
    for k in ("prose_en", "prose_zh", "prose(all)", "code", "agent", "ALL"):
        c = r["chain"].get(k); al = r["allanchor"].get(k)
        if c and al:
            print(f"  {k:11s} chain n={c['n']:5d} a1={c['cond'][0]:.3f} E3={c['E'][2]:.3f} E4={c['E'][3]:.3f} E7={c['E'][-1]:.3f} | "
                  f"all n={al['n']:5d} a1={al['cond'][0]:.3f} a2={al['cond'][1]:.3f} a3={al['cond'][2]:.3f} E3={al['E'][2]:.3f} E4={al['E'][3]:.3f} E7={al['E'][-1]:.3f}")
