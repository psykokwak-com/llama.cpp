import sqlite3, collections, re, sys
db = sqlite3.connect(sys.argv[1])
rows = db.execute("select graphId, count(distinct correlationId) from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null and graphId != 0 group by graphId").fetchall()
L = int(sys.argv[2]) if len(sys.argv) > 2 else 385
W = int(sys.argv[3]) if len(sys.argv) > 3 else 5
tg = tuple(g for g, l in rows if abs(l - L) <= W)
ks = db.execute(f"select k.start, k.end, k.streamId, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.graphId in {tg} order by k.start").fetchall()
def key(name):
    m = re.search(r'\(ggml_type\)(\d+)', name)
    ty = {'8':'Q8_0','12':'Q4_K','13':'Q5_K','14':'Q6_K'}.get(m.group(1), m.group(1)) if m else ''
    return re.split(r'[<(]', name.replace('void ',''), maxsplit=1)[0] + (' ' + ty if ty else '')
ev = []
for i, (s, e, sid, n) in enumerate(ks):
    ev.append((s, 1, i)); ev.append((e, 0, i))
ev.sort()
active = set(); last = None; excl = collections.Counter(); busy = 0; idle = 0; span0 = ks[0][0]
for t, typ, i in ev:
    if last is not None:
        dt = t - last
        if len(active) == 1: excl[key(ks[next(iter(active))][3])] += dt
        if active: busy += dt
        elif dt < 50_000: idle += dt
    last = t
    if typ: active.add(i)
    else: active.discard(i)
nf = L
tot = sum(excl.values())
print(f"per forward: busy {busy/nf/1e3:.0f} us, short idle gaps {idle/nf/1e3:.0f} us, single-kernel (exclusive) time {tot/nf/1e3:.0f} us")
for k, v in excl.most_common(18): print(f"  {k:<46} {v/nf/1e3:7.1f} us exclusive")
