import sqlite3,sys,collections,bisect
db=sqlite3.connect(sys.argv[1]); t0=float(sys.argv[2])*1e9; t1=float(sys.argv[3])*1e9
rt=db.execute("""select r.start,r.end,s.value,r.globalTid from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where r.start>=? and r.end<=? order by r.start""",(t0,t1)).fetchall()
tid=collections.Counter(r[3] for r in rt if r[2].startswith('cudaGraphLaunch')).most_common(1)[0][0]
api=[r for r in rt if r[3]==tid]
k=db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?",(t0,t1)).fetchall()
m=db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=?",(t0,t1)).fetchall()
busy=[]
for s,e in sorted(k+m):
    if busy and s<=busy[-1][1]: busy[-1][1]=max(busy[-1][1],e)
    else: busy.append([s,e])
syncs=[r for r in api if r[2].startswith('cudaStreamSynchronize')]
# cycle = from end of a verify sync to next; detect verify syncs as those following the burst of >=10 graph launches
gls=[r[0] for r in api if r[2].startswith('cudaGraphLaunch')]
ver=[]
for i in range(1,len(syncs)):
    n=bisect.bisect(gls,syncs[i][0])-bisect.bisect(gls,syncs[i-1][1])
    if n>=10: ver.append(syncs[i])
cyc=[(ver[i][1],ver[i+1][1]) for i in range(len(ver)-1) if 4e6<ver[i+1][1]-ver[i][1]<12e6]
os_=db.execute("select o.start,o.end,s.value from OSRT_API o join StringIds s on s.id=o.nameId where o.start>=? and o.end<=? and o.globalTid=? order by o.start",(t0,t1,tid)).fetchall()
bs=[b[0] for b in busy]
cat=collections.Counter(); idle=0; per=0; ioc=0
ostarts=[o[0] for o in os_]; astarts=[a[0] for a in api]
for a,b in cyc:
    per+=b-a
    i=bisect.bisect_left(bs,a)-1
    gaps=[]
    j=max(i,0)
    while j<len(busy)-1 and busy[j][1]<b:
        g0,g1=max(busy[j][1],a),min(busy[j+1][0],b)
        if g1-g0>1e3: gaps.append((g0,g1))
        j+=1
    for g0,g1 in gaps:
        idle+=g1-g0; cov=0
        x=max(0,bisect.bisect_left(astarts,g0-20e6))
        while x<len(api) and api[x][0]<g1:
            o=max(0,min(g1,api[x][1])-max(g0,api[x][0]))
            if o: cat[api[x][2].split('_v')[0]]+=o; cov+=o
            x+=1
        cat['host code (no CUDA API)']+=(g1-g0)-cov
        y=max(0,bisect.bisect_left(ostarts,g0-20e6))
        while y<len(os_) and os_[y][0]<g1:
            ioc+=max(0,min(g1,os_[y][1])-max(g0,os_[y][0])); y+=1
n=len(cyc)
print(f"cycles {n}  period {per/n/1e3:.0f} us  GPU idle {idle/n/1e3:.0f} us/cycle ({100*idle/per:.1f}%)")
for c,v in cat.most_common(10): print(f"  {c:<32}{v/n/1e3:8.1f} us/cycle")
print(f"  inside ioctl (any API)        {ioc/n/1e3:8.1f} us/cycle")
