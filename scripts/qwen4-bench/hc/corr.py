import sqlite3, sys, re
db = sqlite3.connect(sys.argv[1])
k = db.execute("select k.start, k.end, s.value, k.graphId, k.correlationId, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName").fetchall()
m = db.execute("select start, end, case copyKind when 1 then 'H2D' when 2 then 'D2H' else copyKind end ||':'||bytes, 0, correlationId, streamId from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
ev = sorted(k + m)
t_mid = ev[len(ev)//2][0]
i = next(j for j in range(len(ev)) if ev[j][0] >= t_mid and ev[j][2].startswith('D2H:40960'))
t0 = ev[i][0]
api = {c: (s, e, n) for s, e, n, c in db.execute("select r.start, r.end, s.value, r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where r.start between ? and ?", (t0 - 2_000_000, t0 + 1_000_000))}
seen = set()
for s, e, n, g, c, st in ev[i:i+400]:
    key = (g, c) if g else c
    if key in seen: continue
    seen.add(key)
    a = api.get(c)
    nm = re.split(r'[<(]', n.replace('void ', ''), maxsplit=1)[0][:28]
    print(f"gpu {(s-t0)/1e3:8.1f}  st{st:<3} g{g:<3} {nm:<28}  api {((a[0]-t0)/1e3) if a else float('nan'):8.1f} {a[2].split('_v')[0] if a else ''}")
    if (s - t0) > 700_000: break
