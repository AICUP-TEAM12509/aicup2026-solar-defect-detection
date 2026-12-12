import json,sys
from pathlib import Path
import numpy as np,cv2
TEST=Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
SUB=Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
a15=json.loads((SUB/"a15.json").read_text(encoding="utf-8"))
n=sys.argv[1]; k=f"test/IR/image/test_{n}.jpg"
r=cv2.imdecode(np.fromfile(str(TEST/k),np.uint8),1)
r=cv2.resize(r,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
for j,o in enumerate(a15[k]):
    p=(np.array(o["points"])*2).astype(np.int32)
    if o["label"]=="hotspot": cv2.polylines(r,[p],True,(0,255,0),2)
    else: cv2.polylines(r,[p],True,(90,90,90),1)
cv2.imwrite(sys.argv[2],r)
