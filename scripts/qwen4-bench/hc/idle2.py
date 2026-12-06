import sqlite3,sys,collections,re
db=sqlite3.connect(sys.argv[1]); t0=float(sys.argv[2])*1e9; t1=float(sys.argv[3])*1e9
ev=db.execute("select k.start,k.end,s.value,k.graphId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? order by k.start",(t0,t1)).fetchall()
ev+= [(a,b,'MEMCPY',None) for a,b in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=?",(t0,t1)).fetchall()]
ev.sort()
ncyc=len([1 for i,e in enumerate(ev) if e[3]==2 and (i==0 or ev[i-1][3]!=2)])
busy_end=ev[0][1]; idle=0; gaps=collections.defaultdict(lambda:[0,0]); prev=ev[0]
for e in ev[1:]:
    if e[0]>busy_end:
        g=e[0]-busy_end; idle+=g
        if g>1000:
            key=(re.sub(r'<.*','',prev[2])[:28]+f"[g{prev[3]}]", re.sub(r'<.*','',e[2])[:28]+f"[g{e[3]}]")
            gaps[key][0]+=g; gaps[key][1]+=1
    if e[1]>busy_end: busy_end=e[1]; prev=e
span=ev[-1][1]-ev[0][0]
print(f"cycles {ncyc} period {span/ncyc/1e3:.0f} us idle {idle/ncyc/1e3:.0f} us/cycle ({100*idle/span:.1f}%)")
for k,(g,c) in sorted(gaps.items(),key=lambda x:-x[1][0])[:14]:
    print(f"  {g/ncyc/1e3:7.1f} us/cyc  n/cyc {c/ncyc:5.2f}  {k[0]} -> {k[1]}")
