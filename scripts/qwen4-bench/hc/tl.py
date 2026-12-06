import sqlite3,re,sys
db=sqlite3.connect(sys.argv[1])
t0,t1=float(sys.argv[2])*1e9,float(sys.argv[3])*1e9
ev=db.execute("select k.start,k.end,s.value,k.graphId,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? order by k.start",(t0,t1)).fetchall()
ev+= [(a,b,'MEMCPY%d/%d'%(k,sz),None,st) for a,b,k,sz,st in db.execute("select start,end,copyKind,bytes,streamId from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=?",(t0,t1)).fetchall()]
ev.sort()
def show(lo,hi):
    run=None
    for e in ev[lo:hi]:
        name=re.sub(r'<.*','',e[2])[:28]
        if e[3] is not None and run and run[0]==e[3] and 'prologue' not in name:
            run[2]=e[1]; run[3]+=1; continue
        if run: print(f"   graph g{run[0]} s{run[4]} {run[1]/1e3:.1f}-{run[2]/1e3:.1f} n={run[3]}")
        run=None
        if e[3] is not None and 'prologue' not in name:
            run=[e[3],e[0],e[1],1,e[4]]; continue
        print(f"{e[0]/1e3:.1f}-{e[1]/1e3:.1f} {name} g{e[3]} s{e[4]}")
    if run: print(f"   graph g{run[0]} s{run[4]} {run[1]/1e3:.1f}-{run[2]/1e3:.1f} n={run[3]}")
sel=sys.argv[4]; nth=int(sys.argv[5])
hits=[]
for i,e in enumerate(ev):
    if sel in e[2]:
        j=i+1
        while j<len(ev) and ('gate' in ev[j][2]): j+=1
        if j<len(ev) and ev[j][0]-e[1]>float(sys.argv[6])*1e3: hits.append(i)
print(len(hits),"hits")
i=hits[nth]
# walk back to find ~3 graphs before
show(max(0,i-int(sys.argv[7])), i+int(sys.argv[8]))
