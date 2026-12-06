import sqlite3, sys, collections, bisect
S="${QB:-$HOME/qwen4-bench}/hc/"
db=sqlite3.connect("file:"+S+sys.argv[1]+"?mode=ro",uri=True)
c=db.cursor()
T0=float(sys.argv[2])*1e9; T1=float(sys.argv[3])*1e9
strs=dict(c.execute("select id,value from StringIds"))
K=c.execute("select start,end,shortName,gridX*gridY*gridZ,blockX*blockY*blockZ,streamId,graphId,graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<? order by start",(T0,T1)).fetchall()
M=c.execute("select start,end,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<? order by start",(T0,T1)).fetchall()
ev=[(k[0],k[1]) for k in K]+[(m[0],m[1]) for m in M]
ev.sort()
busy=0; gaps=[]; cs,ce=ev[0]
for s,e in ev[1:]:
    if s>ce:
        busy+=ce-cs; gaps.append((s-ce,ce,s)); cs,ce=s,e
    else: ce=max(ce,e)
busy+=ce-cs
wall=T1-T0
print(f"window {wall/1e6:.1f} ms kernels {len(K)} memcpy {len(M)} busy {busy/wall*100:.1f}% sumdur {sum(k[1]-k[0] for k in K)/wall*100:.1f}%")
bins=[(0,1e3),(1e3,2e3),(2e3,5e3),(5e3,2e4),(2e4,1e5),(1e5,3e5),(3e5,1e9)]
for lo,hi in bins:
    g=[x[0] for x in gaps if lo<=x[0]<hi]
    print(f"gaps {lo/1e3:6.0f}-{hi/1e3:8.0f} us: n={len(g):7d} total {sum(g)/1e6:8.2f} ms = {sum(g)/wall*100:5.2f}% of wall")
# kernel families
fam=collections.defaultdict(lambda:[0,0,0,0])
for s,e,n,g,b,st,gi,gn in K:
    f=fam[strs.get(n,str(n))]; f[0]+=1; f[1]+=e-s; f[2]+=g; f[3]+=g*b
tot=sum(f[1] for f in fam.values())
print(f"distinct kernels {len(fam)}")
print(f"{'kernel':60s} {'n':>8s} {'tot_ms':>8s} {'%':>5s} {'avg_us':>7s} {'avg_blk':>8s} {'avg_thr':>9s}")
for n,f in sorted(fam.items(),key=lambda x:-x[1][1])[:45]:
    print(f"{n[:60]:60s} {f[0]:8d} {f[1]/1e6:8.2f} {f[1]/tot*100:5.1f} {f[1]/f[0]/1e3:7.2f} {f[2]/f[0]:8.0f} {f[3]/f[0]:9.0f}")
# occupancy: fraction of kernel time in kernels with < 170 blocks, <1024, etc
for thr in (32,170,680,4096):
    t=sum(e-s for s,e,n,g,b,*_ in K if g<thr); cnt=sum(1 for s,e,n,g,b,*_ in K if g<thr)
    print(f"kernels with grid<{thr}: {cnt/len(K)*100:.1f}% of launches, {t/tot*100:.1f}% of kernel time")
d=sorted(e-s for s,e,*_ in K)
print("dur percentiles us:",[round(d[int(len(d)*p)]/1e3,2) for p in (0.1,0.25,0.5,0.75,0.9,0.99)])
