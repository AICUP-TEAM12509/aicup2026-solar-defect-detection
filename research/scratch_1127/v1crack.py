import json
from collections import Counter
from pathlib import Path
SUB=Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L=lambda n: json.loads((SUB/f"{n}.json").read_text(encoding="utf-8"))
a15,c1,v1=L("a15"),L("c1"),L("v1")
ci={(r["ke"],r["i"]):r for r in json.load(open("crackir.json"))}
rows=[]
for k in v1:
    if "/EO/" not in k: continue
    for i,o in enumerate(v1[k]):
        if o["label"]!="crack": continue
        src="a15conf" if a15[k][i]["label"]=="crack" else ("offadd" if c1[k][i]["label"]=="crack" else "prop")
        r=ci.get((k,i),{})
        rows.append(dict(k=k,i=i,src=src,colour=r.get("colour"),z=r.get("z"),ens=r.get("ens"),irlab=r.get("irlab"),reason=o.get("reason","")[:8]))
for s in ["a15conf","offadd","prop"]:
    R=[r for r in rows if r["src"]==s]
    g=[r for r in R if not r["colour"]]; c=[r for r in R if r["colour"]]
    gz=[r["z"] for r in g if r["z"] is not None]
    print(s,len(R),"greypaired",len(g),"(z>=4: %d, z<2: %d, unmapped %d)"%(sum(z>=4 for z in gz),sum(z<2 for z in gz),sum(r["z"] is None for r in g)),"colourpaired",len(c))
    print("   ens",sorted(round(r["ens"],2) for r in R if r["ens"] is not None))
print("frames",len(set(r["k"] for r in rows)))
fr=Counter(r["k"] for r in rows); print("cracks per frame",Counter(fr.values()))
json.dump(rows,open("v1crack.json","w"))
for r in rows:
    if not r["colour"] and (r["z"] is None or r["z"]<2): print("  noIR",r["src"],r["k"][-12:],r["i"],"z",None if r["z"] is None else round(r["z"],1),"ens",round(r["ens"] or 0,2),r["reason"])
