import sqlite3, re, collections, sys
db = sqlite3.connect(sys.argv[1]); lo, hi = int(sys.argv[2]), int(sys.argv[3])
rows = db.execute("select graphId, count(distinct correlationId) from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null and graphId != 0 group by graphId").fetchall()
tg = tuple(g for g, l in rows if lo <= l <= hi); L = (lo + hi) / 2
ks = db.execute(f"select k.start, k.end, s.value, k.graphId, k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.graphId in {tg} order by k.start").fetchall()
segs = []; cur = None
for s, e, n, g, c in ks:
    b = re.split(r'[<(]', n.replace('void ',''), maxsplit=1)[0]
    if b == 'dsv4_hc_post_f32' or cur is None or cur['gc'] != (g, c):
        if cur: segs.append(cur)
        cur = {'gc': (g, c), 't0': s, 't1': e, 'names': [], 'n': 0}
    cur['t1'] = max(cur['t1'], e); cur['names'].append(b); cur['n'] += 1
segs.append(cur)
for i in range(len(segs) - 1):
    if segs[i+1]['gc'] == segs[i]['gc']: segs[i]['t1'] = segs[i+1]['t0']
tot = collections.Counter(); cnt = collections.Counter(); nk = collections.Counter()
for sg in segs:
    nm = set(sg['names'])
    cls = 'attn' if 'flash_attn_ext_f16' in nm else 'gdn' if any('gated_delta' in x for x in nm) else 'ffn' if 'mul_mat_vec_q_moe' in nm else 'other(' + sg['names'][0][:24] + ')'
    tot[cls] += sg['t1'] - sg['t0']; cnt[cls] += 1; nk[cls] += sg['n']
for k, v in tot.most_common(12): print(f"{k:<36} segs/fwd {cnt[k]/L:5.1f}  kernels/seg {nk[k]/cnt[k]:5.1f}  {v/L/1e3:7.1f} us/fwd  {v/cnt[k]/1e3:6.1f} us/seg")
