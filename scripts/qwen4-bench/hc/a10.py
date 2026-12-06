import sqlite3,sys
def shapes(path,t0,t1,names):
    db=sqlite3.connect(path)
    out={}
    for name in names:
        for r in db.execute("""select k.gridX,k.gridY,k.blockX*k.blockY*k.blockZ,count(*),avg(k.end-k.start),k.dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? and s.value=? group by 1,2,3,6""",(t0*1e9,t1*1e9,name)):
            out[(name,r[0],r[1],r[2],r[5])]=(r[3],r[4]/1e3)
    return out
names=sys.argv[1].split(',')
a=shapes(sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),names)
b=shapes(sys.argv[5],float(sys.argv[6]),float(sys.argv[7]),names)
print("A:",sys.argv[2],"B:",sys.argv[5])
for k in sorted(set(a)|set(b),key=lambda k:-(a.get(k,(0,0))[0]*a.get(k,(0,0))[1]+b.get(k,(0,0))[0]*b.get(k,(0,0))[1])):
    na,da=a.get(k,(0,0)); nb,db_=b.get(k,(0,0))
    print(f"{k[0][:18]:<18} grid={k[1]}x{k[2]} thr={k[3]} shm={k[4]:<6} A n={na:<6} {da:7.2f}us  B n={nb:<6} {db_:7.2f}us")
