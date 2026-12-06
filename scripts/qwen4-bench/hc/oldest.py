import sqlite3, collections, re, sys, heapq
db = sqlite3.connect(sys.argv[1]); lo, hi = int(sys.argv[2]), int(sys.argv[3])
rows = db.execute("select graphId, count(distinct correlationId) from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null and graphId != 0 group by graphId").fetchall()
tg = tuple(g for g, l in rows if lo <= l <= hi); L = (lo + hi) / 2
ks = db.execute(f"select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.graphId in {tg} order by k.start").fetchall()
def key(name):
    m = re.search(r'\(ggml_type\)(\d+)(, (\d+), (true|false))?', name)
    ty = {'8':'Q8_0','12':'Q4_K','13':'Q5_K','14':'Q6_K'}.get(m.group(1), m.group(1)) if m else ''
    b = re.split(r'[<(]', name.replace('void ',''), maxsplit=1)[0]
    if b == 'mul_mat_vec_q_moe' and m and m.group(4): b += ' gateup' if m.group(4) == 'true' else ' down'
    return b + (' ' + ty if ty else '')
ev = sorted([(s, 1, i) for i, (s, e, n) in enumerate(ks)] + [(e, 0, i) for i, (s, e, n) in enumerate(ks)])
active = []; dead = set(); last = None; att = collections.Counter(); cnt = collections.Counter(); gap = 0
for i, (s, e, n) in enumerate(ks): cnt[key(n)] += 1
for t, typ, i in ev:
    while active and active[0][1] in dead: heapq.heappop(active)
    if last is not None:
        if active: att[key(ks[active[0][1]][2])] += t - last
        elif t - last < 50_000: gap += t - last
    last = t
    if typ: heapq.heappush(active, (ks[i][0], i))
    else: dead.add(i)
tot = sum(att.values())
print(f"per forward: attributed busy {tot/L/1e3:.0f} us + short gaps {gap/L/1e3:.0f} us")
for k, v in att.most_common(22): print(f"  {k:<40} n={cnt[k]/L:6.1f}  {v/L/1e3:7.1f} us  ({100*v/tot:4.1f}%)")
