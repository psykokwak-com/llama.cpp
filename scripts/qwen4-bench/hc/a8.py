import sqlite3, sys, collections, statistics as st
S="${QB:-$HOME/qwen4-bench}/hc/"
db=sqlite3.connect("file:"+S+sys.argv[1]+"?mode=ro",uri=True)
c=db.cursor()
T0=float(sys.argv[2])*1e9; T1=float(sys.argv[3])*1e9
strs=dict(c.execute("select id,value from StringIds"))
K=c.execute("select start,end,shortName,streamId,graphId,gridX*gridY*gridZ from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<? order by start",(T0,T1)).fetchall()
# graph ids per stream
gs=collections.defaultdict(collections.Counter)
for k in K: gs[k[3]][k[4]]+=1
print("stream -> graphs:",{s:dict(v.most_common(2)) for s,v in sorted(gs.items())})
# drafter stream = 17, verify streams 18..31, inject 32 (by observation); detect verify chunk0 stream = 18
def merge(evs,gap):
    out=[]
    for s,e in evs:
        if out and s-out[-1][1]<gap: out[-1][1]=max(out[-1][1],e)
        else: out.append([s,e])
    return out
ver=merge([(k[0],k[1]) for k in K if 18<=k[3]<=31],300e3)   # verify bursts
dft=merge([(k[0],k[1]) for k in K if k[3]==17],100e3)
inj=merge([(k[0],k[1]) for k in K if k[3]==32],100e3)
print("verify bursts",len(ver),"draft",len(dft),"inject",len(inj))
rows=[]
import bisect
ds=[d[0] for d in dft]; isx=[i[0] for i in inj]
for i in range(len(ver)-1):
    v0,v1=ver[i]; nv0=ver[i+1][0]
    j=bisect.bisect_left(ds,v1)
    if j>=len(dft) or dft[j][0]>nv0: continue
    d0,d1=dft[j]
    ii=bisect.bisect_left(isx,v1-50e3)
    injd=(inj[ii][1]-inj[ii][0]) if ii<len(inj) and inj[ii][0]<d0 else 0
    # busy inside verify
    kv=[(k[0],k[1]) for k in K[bisect.bisect_left([x[0] for x in K],v0) if False else 0:0]]
    rows.append((v1-v0,d0-v1,injd,d1-d0,nv0-d1,nv0-v0))
def p(name,i):
    v=[r[i]/1e3 for r in rows]; v.sort()
    print(f"{name:34s} mean {st.mean(v):8.1f}us  p50 {v[len(v)//2]:8.1f}  p90 {v[int(len(v)*.9)]:8.1f}")
print("cycles",len(rows))
p("verify GPU span (14 chunks)",0); p("gap verify_end->draft_start",1); p("  of which inject graph busy",2); p("draft GPU span",3); p("gap draft_end->next verify start",4); p("cycle",5)
tot=st.mean([r[5] for r in rows])
print("host-serialized idle/cycle: %.0f us = %.1f%% of cycle"%((st.mean([r[1]-r[2] for r in rows])+st.mean([r[4] for r in rows]))/1e3,(st.mean([r[1]-r[2] for r in rows])+st.mean([r[4] for r in rows]))/tot*100))
# inside-verify union busy and SM coverage
import itertools
Ks=[k[0] for k in K]
busy_in=0; span=0; cov=0; dur=0
for v0,v1 in ver[:-1]:
    a=bisect.bisect_left(Ks,v0); b=bisect.bisect_left(Ks,v1)
    ce=None; cs=None
    for k in K[a:b]:
        if not (18<=k[3]<=31): continue
        d=k[1]-k[0]; dur+=d; cov+=d*min(1.0,k[5]/170.0)
        if ce is None: cs,ce=k[0],k[1]
        elif k[0]>ce: busy_in+=ce-cs; cs,ce=k[0],k[1]
        else: ce=max(ce,k[1])
    if ce: busy_in+=ce-cs
    span+=v1-v0
print("inside verify: union busy %.1f%% of span; duration-weighted SM coverage (min(1,blocks/170)) %.1f%%"%(busy_in/span*100,cov/dur*100))
