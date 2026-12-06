import sqlite3,sys,collections,bisect
db=sqlite3.connect(sys.argv[1])
rt=db.execute("""select r.start,r.end,s.value,r.globalTid,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId order by r.start""").fetchall()
gl=[r for r in rt if r[2].startswith('cudaGraphLaunch')]
tid=collections.Counter(r[3] for r in gl).most_common(1)[0][0]
ts=[r[0] for r in gl if r[3]==tid]
segs=[];s0=ts[0]
for a,b in zip(ts,ts[1:]):
    if b-a>300e6: segs.append((s0,a)); s0=b
segs.append((s0,ts[-1]))
for s in segs: print(f"seg {s[0]/1e9:.2f}-{s[1]/1e9:.2f} {sum(1 for t in ts if s[0]<=t<=s[1])} launches")
seg=max(segs,key=lambda s:sum(1 for t in ts if s[0]<=t<=s[1]))
t0,t1=seg[0]+0.2e9,seg[1]-0.2e9
print("window",t0/1e9,t1/1e9)
k=db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=? order by start",(t0,t1)).fetchall()
m=db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? order by start",(t0,t1)).fetchall()
iv=sorted(k+m); busy=[];
for s,e in iv:
    if busy and s<=busy[-1][1]: busy[-1][1]=max(busy[-1][1],e)
    else: busy.append([s,e])
gaps=[(busy[i][1],busy[i+1][0]) for i in range(len(busy)-1) if busy[i+1][0]-busy[i][1]>2e3]
B=sum(e-s for s,e in busy); T=busy[-1][1]-busy[0][0]
syncs=[r for r in rt if r[3]==tid and r[2].startswith('cudaStreamSynchronize') and t0<=r[0]<=t1]
print(f"busy {100*B/T:.1f}%  gaps>2us {len(gaps)}  idle {sum(b-a for a,b in gaps)/1e3:.0f} us  syncs {len(syncs)}  span {T/1e6:.0f} ms")
os_=db.execute("select o.start,o.end,s.value,o.globalTid from OSRT_API o join StringIds s on s.id=o.nameId where o.start>=? and o.end<=? and o.globalTid=? order by o.start",(t0,t1,tid)).fetchall()
api=[r for r in rt if r[3]==tid and t0<=r[0]<=t1]
def overl(a,b,s,e): return max(0,min(b,e)-max(a,s))
cat=collections.Counter(); ioc=0.0
apis=sorted(api); starts=[r[0] for r in apis]
for a,b in gaps:
    i=bisect.bisect_left(starts,a-5e6)
    cov=0
    while i<len(apis) and apis[i][0]<b:
        s,e,n,_,_=apis[i]; o=overl(a,b,s,e)
        if o: cat[n.split('_v')[0]]+=o; cov+=o
        i+=1
    cat['(no CUDA API: host code)']+=(b-a)-cov
for a,b in gaps:
    for s,e,n,g in os_:
        if s>b: break
        ioc+=overl(a,b,s,e)
tot=sum(cat.values())
print("idle attribution (host thread activity during GPU idle):")
for n,v in cat.most_common(12): print(f"  {n:<36}{v/1e3:10.0f} us {100*v/tot:5.1f}%")
print(f"  of which inside ioctl (WSL dxg): {ioc/1e3:.0f} us {100*ioc/tot:.1f}%")
n_io=sum(1 for o in os_ if o[2]=='ioctl'); t_io=sum(o[1]-o[0] for o in os_ if o[2]=='ioctl')
print(f"decode-thread ioctls >threshold: {n_io} ({n_io/len(syncs):.1f}/sync) {t_io/1e3:.0f} us total, {t_io/1e3/len(syncs):.1f} us/sync")
