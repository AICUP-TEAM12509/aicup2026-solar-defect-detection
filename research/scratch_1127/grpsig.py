import json,csv,glob,os
import numpy as np
from collections import Counter,defaultdict
from PIL import Image
root=glob.glob(r"D:\aicup-solar\data\9_16_train_set\extracted\**\train",recursive=True)[0]
troot=glob.glob(r"D:\aicup-solar\data\9_30_test_set\extracted\**\test",recursive=True)[0]
grp={r["frame_id"]:r["group"] for r in csv.DictReader(open(glob.glob(r"D:\aicup-solar\data\SolarDefectDataset_supplement\extracted\**\train_groups.csv",recursive=True)[0],encoding="utf-8"))}
def area(p):
    p=np.array(p,float); x,y=p[:,0],p[:,1]; return 0.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
sig=defaultdict(list); hr=defaultdict(Counter)
for f in glob.glob(os.path.join(root,"IR","label","*.json")):
    d=json.load(open(f,encoding="utf-8")); fid=os.path.basename(f)[:-5]; g=grp[fid]
    a=[area(s["points"]) for s in d["shapes"]]
    sig[g].append((d["imageWidth"],d["imageHeight"],len(a),np.median(a)))
    for s in d["shapes"]:
        if s["label"]=="hotspot": hr[g][s["reason"][:6]]+=1
for g in sorted(sig):
    s=np.array(sig[g]); sizes=Counter((int(a),int(b)) for a,b,_,_ in s)
    print(g,len(s),"size",dict(sizes),"nmod med",np.median(s[:,2]),"area med %.0f"%np.median(s[:,3]))
pz=json.load(open("palz.json")); col=set(pz)
a15=json.loads(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json",encoding="utf-8").read())
ts=[]
for k,v in a15.items():
    if "/IR/" not in k: continue
    im=Image.open(os.path.join(os.path.dirname(troot),k)); a=[area(o["points"]) for o in v]
    ts.append((k in col,im.size[0],im.size[1],len(a),np.median(a) if a else 0,sum(o["label"]=="hotspot" for o in v)))
ts=np.array(ts,float)
for c in [0,1]:
    s=ts[ts[:,0]==c]; print("test colour" if c else "test grey",len(s),"size",dict(Counter((int(a),int(b)) for a,b in s[:,1:3])),"nmod med",np.median(s[:,3]),"area med %.0f"%np.median(s[:,4]))
    # histogram of nmod
    print("  nmod quantiles",np.percentile(s[:,3],[10,25,50,75,90]),"area q",np.percentile(s[:,4],[10,25,50,75,90]).round())
json.dump(ts.tolist(),open("test_sig.json","w"))
