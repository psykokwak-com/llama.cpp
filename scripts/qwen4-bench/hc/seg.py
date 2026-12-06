import sqlite3,collections,statistics as st,sys
db=sqlite3.connect(sys.argv[1])
rows=db.execute("select k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
gdn=[i for i,r in enumerate(rows) if r[2].startswith('gated_delta_net') or r[2].startswith('gdn_')]
segs=collections.defaultdict(list)
for a,b in zip(gdn,gdn[1:]):
    if rows[a][5]>1 or True: segs[tuple(r[2] for r in rows[a:b])].append(a)
key,starts=max(segs.items(),key=lambda kv:len(kv[1]))
print(len(starts),"segments of",len(key))
adv=[[] for _ in key]; dur=[[] for _ in key]
for s in starts[len(starts)//2:]:
    for o in range(len(key)):
        i=s+o
        pe=max(r[1] for r in rows[i-6:i])
        adv[o].append((rows[i][1]-pe)/1e3); dur[o].append((rows[i][1]-rows[i][0])/1e3)
tot=0
for o,n in enumerate(key):
    m=st.median(adv[o]); tot+=m
    print(f"{o:3d} {n[:40]:<40} dur {st.median(dur[o]):6.2f} adv {m:6.2f}  cum {tot:7.2f}")
