import sqlite3, sys, collections, bisect
S="${QB:-$HOME/qwen4-bench}/hc/"
db=sqlite3.connect("file:"+S+sys.argv[1]+"?mode=ro",uri=True)
c=db.cursor()
T0=float(sys.argv[2])*1e9; T1=T0+float(sys.argv[3])*1e6
strs=dict(c.execute("select id,value from StringIds"))
ck=dict(c.execute("select id,name from ENUM_CUDA_MEMCPY_OPER"))
K=c.execute("select start,end,shortName,streamId,graphId from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<? order by start",(T0,T1)).fetchall()
M=c.execute("select start,end,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<? order by start",(T0,T1)).fetchall()
R=c.execute("select start,end,nameId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME where start>=? and start<? order by start",(T0,T1)).fetchall()
O=c.execute("select start,end,nameId,globalTid from OSRT_API where start>=? and start<? order by start",(T0,T1)).fetchall()
out=[]
# GPU segments: merge per stream with gap<15us
segs=[]
for s,e,n,st,g in K:
    if segs and segs[-1]['st']==st and s-segs[-1]['e']<15e3:
        sg=segs[-1]; sg['e']=max(sg['e'],e); sg['n']+=1; sg['last']=strs.get(n); sg['busy']+=e-s; sg['g'].add(g)
    else: segs.append(dict(s=s,e=e,st=st,n=1,first=strs.get(n),last=strs.get(n),busy=e-s,g={g}))
for sg in segs: out.append((sg['s'],f"GPU s{sg['st']} {sg['n']:4d} kern {(sg['e']-sg['s'])/1e3:8.1f}us (busy {sg['busy']/1e3:7.1f}) graphs={sorted(x for x in sg['g'] if x) [:3]} {sg['first']} .. {sg['last']}"))
for s,e,b,k,st in M: out.append((s,f"GPU s{st} MEMCPY {ck.get(k,'?').replace('CUDA_MEMCPY_KIND_','')} {b}B {(e-s)/1e3:.1f}us"))
# CPU runtime: merge consecutive same-name calls
tids=collections.Counter(r[3] for r in R); 
prev=None
for s,e,n,t in R:
    nm=strs.get(n,'?').split('_v')[0]
    if prev and prev[2]==nm and prev[3]==t and s-prev[1]<20e3 and nm not in('cudaStreamSynchronize','cudaGraphLaunch','cudaEventSynchronize'):
        prev[1]=e; prev[4]+=1; prev[5]+=e-s
    else:
        if prev: out.append((prev[0],f"    CPU t{prev[3]%1000:03d} {prev[2]} x{prev[4]} {prev[5]/1e3:.1f}us (span {(prev[1]-prev[0])/1e3:.1f})"))
        prev=[s,e,nm,t,1,e-s]
if prev: out.append((prev[0],f"    CPU t{prev[3]%1000:03d} {prev[2]} x{prev[4]} {prev[5]/1e3:.1f}us"))
for s,e,n,t in O:
    if e-s>20e3: out.append((s,f"    OS  t{t%1000:03d} {strs.get(n)} {(e-s)/1e3:.1f}us"))
out.sort()
for t,l in out: print(f"{(t-T0)/1e3:9.1f} {l}")
