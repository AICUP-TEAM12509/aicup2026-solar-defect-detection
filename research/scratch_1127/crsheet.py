import json,sys
from pathlib import Path
import numpy as np,cv2
TEST=Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
SUB=Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
v1=json.loads((SUB/"v1.json").read_text(encoding="utf-8"))
rows=json.load(open("v1crack.json"))
sel=sys.argv[1]; out=sys.argv[2]
R=[r for r in rows if eval(sel)]
tiles=[]
for r in R:
    im=cv2.imdecode(np.fromfile(str(TEST/r["k"]),np.uint8),1)
    p=np.array(v1[r["k"]][r["i"]]["points"],float); x0,y0=p.min(0); x1,y1=p.max(0)
    pad=0.25*max(x1-x0,y1-y0); x0,y0=int(max(0,x0-pad)),int(max(0,y0-pad)); x1,y1=int(min(1920,x1+pad)),int(min(1080,y1+pad))
    c=im[y0:y1,x0:x1].copy(); cv2.polylines(c,[(p-[x0,y0]).astype(np.int32)],True,(0,0,255),2)
    s=240/max(c.shape[:2]); c=cv2.resize(c,None,fx=s,fy=s); t=np.zeros((260,240,3),np.uint8); t[:c.shape[0],:c.shape[1]]=c
    cv2.putText(t,f'{r["k"][-8:-4]}:{r["i"]} {r["src"][:4]} {"C" if r["colour"] else "G"}',(2,255),0,.45,(255,255,255),1)
    tiles.append(t)
while len(tiles)%6: tiles.append(np.zeros_like(tiles[0]))
rows_=[np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)]
cv2.imwrite(out,np.vstack(rows_)); print(len(R))
