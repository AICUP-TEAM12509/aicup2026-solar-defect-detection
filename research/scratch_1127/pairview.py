import json,sys
from pathlib import Path
import numpy as np,cv2
TEST=Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
SUB=Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
v1=json.loads((SUB/"v1.json").read_text(encoding="utf-8"))
out=[]
for spec in sys.argv[2:]:
    n,i=spec.split(":"); k=f"test/EO/image/test_{n}.jpg"; ki=k.replace("/EO/","/IR/")
    e=cv2.imdecode(np.fromfile(str(TEST/k),np.uint8),1); r=cv2.imdecode(np.fromfile(str(TEST/ki),np.uint8),1)
    p=np.array(v1[k][int(i)]["points"],np.int32); cv2.polylines(e,[p],True,(0,0,255),5)
    for o in v1[ki]:
        if o["label"]=="hotspot": cv2.polylines(r,[np.array(o["points"],np.int32)],True,(0,255,0),1)
    e=cv2.resize(e,(960,540)); r=cv2.resize(r,(675,540))
    out.append(np.hstack([e,r]))
cv2.imwrite(sys.argv[1],np.vstack(out))
