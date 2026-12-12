import os,sys
os.environ['YOLO_CONFIG_DIR']='D:/aicup-solar/runs/wp20/ultralytics-config'
from pathlib import Path
from ultralytics import YOLO
R=Path('D:/aicup-solar/runs/wp20');m=YOLO(str(R/'training/wp20-IR-fold0-v1/weights/last.pt'))
for part in ['train','val']:
    paths=[p for p in (R/'dataset/IR'/f'{part}-fold0.txt').read_text().split() if '-palette' not in p]
    pos=[p for p in paths if Path(p.replace('images','labels').replace('.png','.txt')).read_text().strip()][:60]
    n=0;g=0
    for p in pos:
        r=m.predict(p,imgsz=1024,conf=.25,verbose=False)[0]; n+=0 if r.obb is None else len(r.obb)
        g+=len(Path(p.replace('images','labels').replace('.png','.txt')).read_text().strip().splitlines())
    print(part,'images',len(pos),'gt',g,'pred@.25',n)
