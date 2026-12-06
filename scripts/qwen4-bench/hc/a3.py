import sqlite3, sys, collections, bisect
S="${QB:-$HOME/qwen4-bench}/hc/"
db=sqlite3.connect("file:"+S+sys.argv[1]+"?mode=ro",uri=True)
c=db.cursor()
T0=float(sys.argv[2])*1e9; T1=float(sys.argv[3])*1e9; MIN=float(sys.argv[4])*1e3
strs=dict(c.execute("select id,value from StringIds"))
K=c.execute("select start,end,shortName,streamId,graphId from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<? order by start",(T0,T1)).fetchall()
M=c.execute("select start,end,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<? order by start",(T0,T1)).fetchall()
ck=dict(c.execute("select id,name from ENUM_CUDA_MEMCPY_OPER"))
ev=[(k[0],k[1],strs.get(k[2]),k[3],k[4]) for k in K]+[(m[0],m[1],f"memcpy_{ck.get(m[3])}_{m[2]}B",m[4],None) for m in M]
ev.sort()
R=c.execute("select start,end,nameId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME where end>=? and start<? order by start",(T0,T1)).fetchall()
Rs=[r[0] for r in R]
sig=collections.defaultdict(lambda:[0,0,collections.Counter()])
ce=ev[0][1]; last=ev[0]
for e in ev[1:]:
    if e[0]>ce:
        g=e[0]-ce
        if g>=MIN:
            # runtime calls overlapping the gap
            i=bisect.bisect_left(Rs,ce-3e6); calls=collections.Counter()
            while i<len(R) and R[i][0]<e[0]:
                r=R[i]
                ov=min(r[1],e[0])-max(r[0],ce)
                if ov>0: calls[strs.get(r[2],'?').split('_v')[0]]+=ov
                i+=1
            s=sig[(last[2],last[3],e[2],e[3])]; s[0]+=1; s[1]+=g
            for k,v in calls.items(): s[2][k]+=v
        ce=e[1]; last=e
    elif e[1]>ce: ce=e[1]; last=e
wall=T1-T0
tot=sum(s[1] for s in sig.values())
print(f"gaps>={MIN/1e3:.0f}us total {tot/1e6:.1f} ms = {tot/wall*100:.1f}% of wall")
for k,s in sorted(sig.items(),key=lambda x:-x[1][1])[:22]:
    print(f"\n{s[0]:5d}x avg {s[1]/s[0]/1e3:7.1f}us tot {s[1]/1e6:7.1f}ms ({s[1]/wall*100:4.1f}%)  after [{k[0]}@s{k[1]}] -> before [{k[2]}@s{k[3]}]")
    print("     cpu during gap (us avg):", ", ".join(f"{n}={v/s[0]/1e3:.0f}" for n,v in s[2].most_common(6)))
