"""Grey IR polarity: compare bright-blob z vs dark-blob z (inverted image) per module, train vs test."""
import json, sys, glob, os
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
import aicup_solar.ir_blob as B
from shapely.geometry import Polygon
S = Path(__file__).parent
cols = set(json.load(open(S/'palz.json',encoding='utf-8')))
troot=glob.glob(r"D:\aicup-solar\data\9_30_test_set\extracted\**\test",recursive=True)[0]
root=glob.glob(r"D:\aicup-solar\data\9_16_train_set\extracted\**\train",recursive=True)[0]
a15=json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json",encoding='utf-8'))
def load(p):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
def feats(rgb, polys):
    zb = B.module_scores(rgb, polys)["z"]
    zd = B.module_scores(255-rgb, polys)["z"]
    g = rgb.mean(2); m = np.zeros(g.shape, np.uint8)
    for P in polys: cv2.fillPoly(m, [np.round(np.asarray(P.exterior.coords)).astype(np.int32)], 1)
    mod = g[m>0].mean() if m.any() else np.nan; bg = g[m==0].mean() if (m==0).any() else np.nan
    return np.asarray(zb), np.asarray(zd), mod-bg
out = {}
rows=[]
for f in sorted(glob.glob(os.path.join(root,"IR","label","*.json"))):
    d=json.load(open(f,encoding="utf-8"))
    polys=[Polygon(s["points"]) for s in d["shapes"]]; lab=[s["label"] for s in d["shapes"]]
    if not polys: continue
    zb,zd,c=feats(load(os.path.join(root,"IR","image",os.path.basename(f)[:-5]+".jpg")),polys)
    rows.append(dict(split='train',k=os.path.basename(f),zb=zb.tolist(),zd=zd.tolist(),c=float(c),lab=lab))
for k,v in a15.items():
    if '/IR/' not in k or k in cols or not v: continue
    polys=[Polygon(o["points"]) for o in v]
    zb,zd,c=feats(load(os.path.join(os.path.dirname(troot),k)),polys)
    rows.append(dict(split='test',k=k,zb=zb.tolist(),zd=zd.tolist(),c=float(c),lab=[o['label'] for o in v]))
json.dump(rows,open(S/'polar.json','w'))
for sp in ['train','test']:
    R=[r for r in rows if r['split']==sp]
    mb=np.array([max(r['zb']) for r in R]); md=np.array([max(r['zd']) for r in R]); c=np.array([r['c'] for r in R])
    print(sp,'frames',len(R),'max bright z>=8',(mb>=8).mean().round(3),'max dark z>=8',(md>=8).mean().round(3),
          'dark>bright&dark>=8',((md>bright)&(md>=8)).mean().round(3) if (bright:=mb) is not None else 0,
          'module-bg contrast q',np.percentile(c,[10,25,50,75,90]).round(1))
    if sp=='train':
        zz=[(z,l) for r in R for z,l in zip(r['zd'],r['lab'])]
        hd=[l=='hotspot' for z,l in zz if z>=8]; print('  train dark z>=8 modules',len(hd),'P(hot)',np.mean(hd).round(3) if hd else None)
