import sqlite3, collections, sys
db = sqlite3.connect(sys.argv[1])
k = db.execute("select k.start, k.end, 'K:'||s.value, k.graphId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName").fetchall()
m = db.execute("select start, end, 'M:'||copyKind||':'||bytes, 0 from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
ev = sorted(k + m)
t_mid = ev[len(ev)//2][0]
win = [e for e in ev if t_mid <= e[0] < t_mid + 30_000_000]
busy_end = win[0][1]; gaps = []
for i in range(1, len(win)):
    s, e, n, g = win[i]
    if s - busy_end > 15_000:
        gaps.append((busy_end, s, win[i-1][2][:60], n[:60], win[i-1][3], g))
    busy_end = max(busy_end, e)
tot = sum(b - a for a, b, *_ in gaps)
print(f"window 30 ms: {len(gaps)} gaps >15us, total {tot/1e6:.2f} ms")
c = collections.defaultdict(list)
for a, b, p, n, gp, gn in gaps:
    c[(p.split('(')[0][:50], n.split('(')[0][:50])].append(b - a)
for key, v in sorted(c.items(), key=lambda x: -sum(x[1]))[:12]:
    print(f"{len(v):4d} x {sum(v)/len(v)/1e3:7.1f} us  {key[0]}  ->  {key[1]}")
