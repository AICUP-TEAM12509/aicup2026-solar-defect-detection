import json,sys,pickle
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import link,project,module_at,read_grey,TEST
from shapely.geometry import Polygon
SUB=Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
v1=json.loads((SUB/"v1.json").read_text(encoding="utf-8"))
eo=[k for k in v1 if "/EO/" in k]
cache=Path("eolinks.pkl")
if cache.exists(): links=pickle.load(open(cache,"rb"))
else:
    links=link({k:read_grey(TEST/k) for k in eo},8,60); pickle.dump(links,open(cache,"wb"))
print("links",len(links))
polys={k:[Polygon(o["points"]).buffer(0) for o in v1[k]] for k in eo}
rows=json.load(open("v1crack.json")); idx={(r["k"],r["i"]):n for n,r in enumerate(rows)}
par=list(range(len(rows)))
def f(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
seen=defaultdict(list)  # node -> list of (kb, module label in v1)
for ka,kb,H in links:
    for i,o in enumerate(v1[ka]):
        if o["label"]!="crack": continue
        q=project(H,np.asarray(o["points"],float).mean(0))
        j=module_at(polys[kb],q) if (0<=q[0]<1920 and 0<=q[1]<1080) else None
        if j is None: continue
        seen[idx[(ka,i)]].append((kb,j,v1[kb][j]["label"]))
        if (kb,j) in idx: par[f(idx[(ka,i)])]=f(idx[(kb,j)])
cl=defaultdict(list)
for n in range(len(rows)): cl[f(n)].append(n)
print("clusters",len(cl))
for c,ns in sorted(cl.items(),key=lambda x:-len(x[1])):
    srcs=Counter(rows[n]["src"] for n in ns); fr=[rows[n]["k"][-12:-4]+":"+str(rows[n]["i"]) for n in ns]
    zz=[round(rows[n]["z"],1) for n in ns if rows[n]["z"] is not None]
    col=sum(bool(rows[n]["colour"]) for n in ns)
    nviews=len(set(kb for n in ns for kb,_,_ in seen[n])|set(rows[n]["k"] for n in ns))
    print(len(ns),dict(srcs),"colourpaired",col,"z",zz,"views",nviews,fr[:8],rows[ns[0]]["reason"])
