import sqlite3, sys
S="${QB:-$HOME/qwen4-bench}/hc/"
db=sqlite3.connect("file:"+S+sys.argv[1]+"?mode=ro",uri=True)
c=db.cursor()
print(c.execute("select min(start),max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchall())
# per-second kernel counts to find phases
rows=c.execute("select start/1000000000 s, count(*), sum(end-start)/1e6, count(distinct streamId) from CUPTI_ACTIVITY_KIND_KERNEL group by s order by s").fetchall()
for r in rows: print(r)
print(c.execute("select streamId,count(*),sum(end-start)/1e6 from CUPTI_ACTIVITY_KIND_KERNEL group by 1").fetchall())
print(c.execute("select launchType,count(*) from CUPTI_ACTIVITY_KIND_KERNEL group by 1").fetchall())
print(c.execute("select * from ENUM_CUDA_KERNEL_LAUNCH_TYPE").fetchall())
