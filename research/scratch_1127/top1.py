import json,csv,glob
import numpy as np
from collections import defaultdict,Counter
grp={r["frame_id"]:r["group"] for r in csv.DictReader(open(glob.glob(r"D:\aicup-solar\data\SolarDefectDataset_supplement\extracted\**\train_groups.csv",recursive=True)[0],encoding="utf-8"))}
def frames(rows):
    F=defaultdict(list)
    for r in rows: F[r["k"]].append(r)
    return F
tr=frames(json.load(open("persist_train.json")))
print("TRAIN per group: frames, w/hot, top1-z is hot (among w/hot), maxz med (hot frames / no-hot frames), P(hot|top1 & z>=T)")
for g in sorted(set(grp.values())):
    ks=[k for k in tr if grp[k]==g]; nh=0; t1=0; mzh=[]; mzn=[]; ranks=[]
    for k in ks:
        R=tr[k]; z=np.array([r["z"] for r in R]); h=np.array([r["lab"]=="hotspot" for r in R])
        o=np.argsort(-z)
        if h.any():
            nh+=1; t1+=h[o[0]]; mzh.append(z.max()); ranks.append(int(np.where(h[o])[0][0]))
        else: mzn.append(z.max())
    print(g,len(ks),nh,t1,"maxz hot %.1f nohot %.1f"%(np.median(mzh) if mzh else np.nan,np.median(mzn) if mzn else np.nan),"rank hist",Counter(min(r,5) for r in ranks))
# all train: top1 rule precision by maxz threshold
rows=[]
for k,R in tr.items():
    z=np.array([r["z"] for r in R]); h=np.array([r["lab"]=="hotspot" for r in R]); i=z.argmax()
    rows.append((z[i],h[i],h.sum(),len(R),grp[k]))
rows=np.array(rows,dtype=object)
for T in [2,3,4,6,8,12]:
    m=rows[:,0].astype(float)>=T; print("train top1 z>=%d: n=%d prec=%.2f"%(T,m.sum(),rows[m,1].astype(float).mean()))
te=frames(json.load(open("persist_test.json")))
sig=json.load(open("test_sig.json"))
mz=np.array([max(r["z"] for r in R) for R in te.values()]); nm=np.array([len(R) for R in te.values()])
print("TEST grey frames",len(te),"maxz quantiles",np.percentile(mz,[25,50,75,90]).round(1))
for T in [2,3,4,6,8,12]: print(" test grey frames with maxz>=%d: %d"%(T,(mz>=T).sum()))
# a15 grey hot per frame
nh=np.array([sum(r["lab"]=="hotspot" for r in R) for R in te.values()])
print("a15 grey hot per frame",Counter(nh))
# by nmod bin
for lo,hi in [(1,7),(7,13),(13,40),(40,200)]:
    m=(nm>=lo)&(nm<hi); print(" nmod[%d,%d) frames %d maxz med %.1f a15hot %d"%(lo,hi,m.sum(),np.median(mz[m]),nh[m].sum()))
trn=np.array([len(R) for R in tr.values()]); trh=np.array([sum(r["lab"]=="hotspot" for r in R) for R in tr.values()])
for lo,hi in [(1,7),(7,13),(13,40),(40,200)]:
    m=(trn>=lo)&(trn<hi); print(" TRAIN nmod[%d,%d) frames %d hot %d"%(lo,hi,m.sum(),trh[m].sum()))
