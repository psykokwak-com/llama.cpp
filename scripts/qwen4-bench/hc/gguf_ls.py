import struct,sys,glob
T={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',30:'BF16'}
def rd(f,fmt):
    n=struct.calcsize(fmt); return struct.unpack(fmt,f.read(n))
def rstr(f):
    (n,)=rd(f,'<Q'); return f.read(n).decode('utf8','replace')
def rval(f,t):
    m={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
    if t in m: return rd(f,m[t])[0]
    if t==8: return rstr(f)
    if t==9:
        (et,)=rd(f,'<I'); (n,)=rd(f,'<Q')
        if et in m:
            sz=struct.calcsize(m[et]); 
            if n>64: f.seek(sz*n,1); return f'[{n}]'
            return [rd(f,m[et])[0] for _ in range(n)]
        out=[rval(f,et) for _ in range(n)]
        return out if n<=16 else f'[{n}]'
for p in sys.argv[2:]:
    f=open(p,'rb'); magic=f.read(4); (ver,)=rd(f,'<I'); (nt,nkv)=rd(f,'<QQ')
    kv={}
    for _ in range(nkv):
        k=rstr(f); (t,)=rd(f,'<I'); kv[k]=rval(f,t)
    if sys.argv[1]=='kv':
        for k,v in kv.items():
            if 'token' not in k or 'id' in k: print(k,'=',str(v)[:120])
    ts=[]
    for _ in range(nt):
        n=rstr(f); (nd,)=rd(f,'<I'); dims=rd(f,'<'+'Q'*nd); (ty,)=rd(f,'<I'); (off,)=rd(f,'<Q'); ts.append((n,dims,ty,off))
    ts2=sorted(ts,key=lambda x:x[3])
    size={ts2[i][0]:(ts2[i+1][3]-ts2[i][3] if i+1<len(ts2) else 0) for i in range(len(ts2))}
    if sys.argv[1]!='kv':
        for n,dims,ty,off in ts:
            if sys.argv[1] in n or (sys.argv[1]=='top' and not n.startswith('blk.')):
                print(f"{n:<44}{str(list(dims)):<24}{T.get(ty,ty):<8}{size[n]:>12}")
