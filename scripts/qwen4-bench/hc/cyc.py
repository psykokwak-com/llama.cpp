import sqlite3, sys, re
db = sqlite3.connect(sys.argv[1])
k = db.execute("select k.start, k.end, s.value, k.graphId, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName").fetchall()
m = db.execute("select start, end, case copyKind when 1 then 'H2D' when 2 then 'D2H' when 8 then 'D2D' else copyKind end ||':'||bytes, 0, streamId from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
ev = sorted(k + m)
t_mid = ev[len(ev)//2][0]
i = next(j for j in range(len(ev)) if ev[j][0] >= t_mid and ev[j][2].startswith('D2H:40960'))
win = ev[i:i+4000]
busy_end = win[0][1]; t0 = win[0][0]; out = []
nm = lambda n: re.split(r'[<(]', n.replace('void ', ''), maxsplit=1)[0][:34]
for j in range(1, len(win)):
    s, e, n, g, st = win[j]
    if s - busy_end > 8_000:
        out.append(f"{(busy_end-t0)/1e3:8.1f} gap {(s-busy_end)/1e3:6.1f} us  after {nm(win[j-1][2])} (g{win[j-1][3]})  before {nm(n)} (g{g} st{st})")
    busy_end = max(busy_end, e)
    if (s - t0) > 12_500_000: break
print("\n".join(out))
