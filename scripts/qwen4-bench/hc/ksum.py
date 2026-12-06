import sqlite3,sys,collections,re
db=sqlite3.connect(sys.argv[1]); t0=float(sys.argv[2])*1e9; t1=float(sys.argv[3])*1e9
cols=[r[1] for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
gcol='graphExecId' if 'graphExecId' in cols else ('graphId' if 'graphId' in cols else None)
q=f"select k.start,k.end,s.value,{('k.'+gcol) if gcol else '0'},k.gridX*k.gridY*k.gridZ,k.blockX*k.blockY*k.blockZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? order by k.start"
ks=db.execute(q,(t0,t1)).fetchall()
per_exec=collections.Counter(k[3] for k in ks)
# graph execs: the target's are those with the largest kernels-per-launch; split by the median of per-exec kernel totals
launch_sizes=collections.defaultdict(list)
cur=None;n=0
for k in ks:
    if k[3]!=cur:
        if cur is not None: launch_sizes[cur].append(n)
        cur=k[3];n=0
    n+=1
if cur is not None: launch_sizes[cur].append(n)
ex_stats=sorted(((e,len(v),sum(v)/len(v)) for e,v in launch_sizes.items()),key=lambda x:-x[1]*x[2])
print("graph execs (id, runs, kernels/run, total us):")
tot_by_exec=collections.Counter()
for k in ks: tot_by_exec[k[3]]+=k[1]-k[0]
for e,r,kpr in ex_stats[:12]: print(f"  {e!s:>8} {r:6d} {kpr:8.1f} {tot_by_exec[e]/1e3:10.0f}")
ncyc=int(sys.argv[4]) if len(sys.argv)>4 else 1
sel=set(int(x) for x in sys.argv[5].split(',')) if len(sys.argv)>5 else None
agg=collections.defaultdict(lambda:[0,0])
for k in ks:
    if sel is not None and k[3] not in sel: continue
    nm=re.sub(r'<.*','',k[2])
    agg[nm][0]+=k[1]-k[0]; agg[nm][1]+=1
tot=sum(v[0] for v in agg.values())
print(f"kernel time per cycle {tot/ncyc/1e3:.0f} us over {ncyc} cycles")
for nm,(t,c) in sorted(agg.items(),key=lambda x:-x[1][0])[:30]:
    print(f"  {t/ncyc/1e3:8.1f} us {100*t/tot:5.1f}% n/cyc {c/ncyc:6.1f} avg {t/c/1e3:7.2f}  {nm[:70]}")
