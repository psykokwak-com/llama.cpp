import sqlite3,sys,collections,re
db=sqlite3.connect(sys.argv[1]); t0=float(sys.argv[2])*1e9; t1=float(sys.argv[3])*1e9
ev=db.execute("select k.start,k.end,s.value,k.graphId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? order by k.start",(t0,t1)).fetchall()
ev+= [(a,b,'MEMCPY',None) for a,b in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=?",(t0,t1)).fetchall()]
ev.sort()
gates=[e for e in ev if 'gate_wait' in e[2] or 'prologue_gate' in e[2]]
ev=[e for e in ev if 'gate_wait' not in e[2] and 'prologue_gate' not in e[2]]
ngate=collections.Counter(e[3] for e in gates)
ncyc=max(collections.Counter(e[3] for e in gates if 'prologue_gate' in e[2]).values()) if any('prologue_gate' in e[2] for e in gates) else len(gates)/2
gwait=sum(e[1]-e[0] for e in gates)
busy_end=ev[0][1]; idle=0; skipped=0; gaps=collections.defaultdict(lambda:[0,0]); prev=ev[0]
for e in ev[1:]:
    if e[0]>busy_end+1e6:
        skipped+=e[0]-busy_end; busy_end=e[1]; prev=e; continue
    if e[0]>busy_end:
        g=e[0]-busy_end; idle+=g
        if g>1000:
            key=(re.sub(r'<.*','',prev[2])[:30]+f"[g{prev[3]}]", re.sub(r'<.*','',e[2])[:30]+f"[g{e[3]}]")
            gaps[key][0]+=g; gaps[key][1]+=1
    if e[1]>busy_end: busy_end=e[1]; prev=e
span=ev[-1][1]-ev[0][0]-skipped
print(f"gates {len(gates)} by graph {dict(ngate)}  cycles~{ncyc:.0f} period {span/ncyc/1e3:.0f} us idle {idle/ncyc/1e3:.0f} us/cycle ({100*idle/span:.1f}%), gate spin {gwait/ncyc/1e3:.0f} us/cycle")
small=idle-sum(g for g,c in gaps.values())
print(f"  gaps<1us total {small/ncyc/1e3:.1f} us/cyc")
for k,(g,c) in sorted(gaps.items(),key=lambda x:-x[1][0])[:16]:
    print(f"  {g/ncyc/1e3:7.1f} us/cyc  n/cyc {c/ncyc:5.2f}  {k[0]} -> {k[1]}")
