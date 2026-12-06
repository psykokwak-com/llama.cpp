import sqlite3, sys, collections, re
db = sqlite3.connect(sys.argv[1])
rows = db.execute("select k.start, k.end, k.streamId, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.demangledName order by k.start").fetchall()
t_mid = rows[len(rows)//2][0]
win = [r for r in rows if t_mid <= r[0] < t_mid + 1_000_000_000]
def qtype(name):
    m = re.search(r'\(ggml_type\)(\d+)', name)
    if m: return {'8':'Q8_0','12':'Q4_K','13':'Q5_K','14':'Q6_K','20':'IQ4_NL'}.get(m.group(1), 't'+m.group(1))
    for t in ('q8_0','q4_K','q5_K','q6_K'):
        if t in name: return t.upper()
    return None
def base(name):
    return re.split(r'[<(]', name, 1)[0].replace('void ', '')
busy_end = None; gaps = []; prev = None; total = 0; span0 = win[0][0]; span1 = max(r[1] for r in win)
for st, en, sid, name in win:
    if busy_end is not None and st > busy_end:
        gaps.append((st - busy_end, prev, (base(name), qtype(name))))
    if busy_end is None or st > busy_end:
        total += en - st
    elif en > busy_end:
        total += en - busy_end
    busy_end = en if busy_end is None else max(busy_end, en)
    prev = (base(name), qtype(name))
span = span1 - span0
print(f"window {span/1e6:.1f} ms, {len(win)} kernels, GPU busy {100*total/span:.1f}%")
small = [g for g in gaps if g[0] < 50_000]
print(f"gaps < 50us: {len(small)}, total {sum(g[0] for g in small)/1e6:.2f} ms ({100*sum(g[0] for g in small)/span:.1f}% of window), mean {sum(g[0] for g in small)/max(1,len(small))/1e3:.2f} us")
big = [g for g in gaps if g[0] >= 50_000]
print(f"gaps >= 50us (host round trips): {len(big)}, total {sum(g[0] for g in big)/1e6:.2f} ms ({100*sum(g[0] for g in big)/span:.1f}%)")
same = [g[0] for g in small if g[1] and g[1][1] and g[2][1] and g[1][1] == g[2][1]]
diff = [g[0] for g in small if g[1] and g[1][1] and g[2][1] and g[1][1] != g[2][1]]
nq = [g[0] for g in small if not (g[1] and g[1][1] and g[2][1])]
for lbl, v in (("quant kernel -> same quant type", same), ("quant kernel -> other quant type", diff), ("involving non-matmul kernels", nq)):
    if v: print(f"  {lbl:<36} n={len(v):6d} mean gap {sum(v)/len(v)/1e3:.2f} us")
