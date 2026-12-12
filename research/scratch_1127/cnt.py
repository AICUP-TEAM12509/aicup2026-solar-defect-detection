import json,sys
from pathlib import Path
pz=json.load(open("palz.json")); col=set(pz)
SUB=Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
fs={"greyonly":r"D:\aicup-solar\runs\wp7\submissions\cand-wp12-blob8-greyonly\cand-wp12-blob8-greyonly.json"}
for n in ["w12d","w28","r1","a15","x1","e1","o1","v1m","vr","vh","p1","sub03"]:
    p=SUB/f"{n}.json"
    if p.exists(): fs[n]=str(p)
for n,p in fs.items():
    d=json.loads(Path(p).read_text(encoding="utf-8"))
    g=c=0
    for k,v in d.items():
        if "/IR/" not in k: continue
        h=sum(o["label"]=="hotspot" for o in v)
        if k in col: c+=h
        else: g+=h
    print(n,"grey",g,"colour",c,"IRframes",sum("/IR/" in k for k in d))
