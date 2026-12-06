import sqlite3, sys, re
db = sqlite3.connect(sys.argv[1])
k = db.execute("select k.start, k.end, s.value, k.graphId, k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName").fetchall()
m = db.execute("select start, end, case copyKind when 1 then 'H2D' when 2 then 'D2H' else copyKind end ||':'||bytes, 0, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
ev = sorted(k + m)
t_mid = ev[len(ev)//2][0]
i = next(j for j in range(len(ev)) if ev[j][0] >= t_mid and ev[j][2].startswith('D2H:40960'))
t0 = ev[i][0]
rt = db.execute("select r.start, r.end, s.value, r.globalTid, r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where r.start between ? and ? order by r.start", (t0 - 900_000, t0 + 700_000)).fetchall()
os_ = db.execute("select o.start, o.end, s.value, o.globalTid from OSRT_API o join StringIds s on s.id=o.nameId where o.start between ? and ? order by o.start", (t0 - 900_000, t0 + 700_000)).fetchall()
gpu = [e for e in ev if t0 - 900_000 <= e[0] <= t0 + 700_000]
rows = [(s, e, 'API ' + n.split('_v')[0], tid % 1000) for s, e, n, tid, c in rt] + [(s, e, 'OS  ' + n, tid % 1000) for s, e, n, tid in os_ if e - s > 3000] + [(s, e, 'GPU ' + re.split(r'[<(]', n.replace('void ', ''), maxsplit=1)[0][:30] + f' g{g}', 0) for s, e, n, g, c in gpu]
rows.sort()
last_gpu = None
for s, e, n, tid in rows:
    if n.startswith('GPU') and last_gpu and n == last_gpu and e - s < 20000: continue
    if n.startswith('GPU'): last_gpu = n
    print(f"{(s-t0)/1e3:8.1f} {(e-s)/1e3:7.1f} t{tid:<4} {n}")
