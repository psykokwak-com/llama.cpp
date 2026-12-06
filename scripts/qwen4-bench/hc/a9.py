import sqlite3,sys,collections
db=sqlite3.connect(sys.argv[1]); t0=float(sys.argv[2])*1e9; t1=float(sys.argv[3])*1e9
rows=db.execute("""select k.start,k.end,s.value,k.streamId,k.gridX*k.gridY*k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? order by k.start""",(t0,t1)).fetchall()
wall=collections.Counter(); cnt=collections.Counter(); dur=collections.Counter(); gap=collections.Counter()
nl=sum(1 for r in rows if r[2]=='topk_moe_cuda')
for i in range(len(rows)-1):
    s,e,n,st,g=rows[i]; ns=rows[i+1][0]
    w=ns-s
    if w>200e3: w=e-s
    wall[n]+=w; cnt[n]+=1; dur[n]+=e-s; gap[n]+=max(0,ns-e) if ns-e<200e3 else 0
tw=sum(wall.values())
print(f"layers={nl} wall_us/layer={tw/1e3/nl:.1f} kernels/layer={len(rows)/nl:.1f}")
print(f"{'kernel':<40}{'n/lyr':>7}{'wall/lyr':>9}{'%':>6}{'wall/k':>7}{'dur/k':>7}{'gap/k':>7}")
for n,w in wall.most_common(40):
    print(f"{n[:39]:<40}{cnt[n]/nl:7.2f}{w/1e3/nl:9.2f}{100*w/tw:6.1f}{w/1e3/cnt[n]:7.2f}{dur[n]/1e3/cnt[n]:7.2f}{gap[n]/1e3/cnt[n]:7.2f}")
