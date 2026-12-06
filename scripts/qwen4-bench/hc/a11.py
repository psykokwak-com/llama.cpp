import sqlite3,sys,collections
db=sqlite3.connect(sys.argv[1])
rt=db.execute("""select r.start,r.end,s.value,r.globalTid,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId order by r.start""").fetchall()
gl=[r for r in rt if r[2].startswith('cudaGraphLaunch')]
tid=collections.Counter(r[3] for r in gl).most_common(1)[0][0]
print("decode tid",tid,"graphlaunches",len(gl))
ts=[r[0] for r in gl if r[3]==tid]
# find densest 1.5 s window = decode of request 2
best=(0,0)
j=0
for i in range(len(ts)):
    while ts[i]-ts[j]>8e9: j+=1
    if i-j>best[0]: best=(i-j,j)
t0=ts[best[1]]; t1=t0+8e9
print("window",t0/1e9,t1/1e9,"launches",best[0])
os_=db.execute("""select o.start,o.end,s.value,o.globalTid from OSRT_API o join StringIds s on s.id=o.nameId where o.start>=? and o.end<=? order by o.start""",(t0,t1)).fetchall()
by=collections.defaultdict(lambda:[0,0.0])
for s,e,n,g in os_:
    k=(n,'decode' if g==tid else str(g)); by[k][0]+=1; by[k][1]+=(e-s)/1e3
for k,v in sorted(by.items(),key=lambda x:-x[1][1])[:20]: print(f"{k[0]:<24}{k[1]:<20}{v[0]:7d}{v[1]:12.1f} us")
api=collections.defaultdict(lambda:[0,0.0])
for s,e,n,g,c in rt:
    if g==tid and s>=t0 and e<=t1: api[n][0]+=1; api[n][1]+=(e-s)/1e3
print("--- CUDA API on decode thread")
for n,v in sorted(api.items(),key=lambda x:-x[1][1])[:20]: print(f"{n:<40}{v[0]:7d}{v[1]:12.1f} us{v[1]/max(1,v[0]):9.2f}")
open(sys.argv[2],'w').write(f"{tid} {t0} {t1}\n")
