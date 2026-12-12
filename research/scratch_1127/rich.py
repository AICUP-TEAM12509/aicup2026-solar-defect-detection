import json, numpy as np
S='C:/Users/李尼克/Desktop/testapp/aicup-solar/submissions/'
L=lambda n: json.load(open(S+n+'.json',encoding='utf-8'))
a15,a05,a10,v1=L('a15'),L('a05'),L('a10'),L('v1')
col=set(json.load(open('palz.json',encoding='utf-8')))
print('colour frames',len(col), list(col)[:2])
ir=[k for k in a15 if '/IR/' in k]
def hs(d,k): return {i for i,o in enumerate(d[k]) if o['label']=='hotspot'}
rows=[]
for k in ir:
    if k not in col: continue
    A=hs(a15,k); B=hs(a05,k)-A; C=hs(a10,k)-A
    rows.append((k,len(a15[k]),len(A),len(C),len(B)))
n=np.array([r[2] for r in rows]); e=np.array([r[4] for r in rows]); m=np.array([r[1] for r in rows])
print('a15 colour hot total',n.sum(),'per-frame quantiles',np.percentile(n,[0,10,25,50,75,90,100]))
print('a05 extra total',e.sum(),np.percentile(e,[0,10,25,50,75,90,100]))
print('corr n vs extra',np.corrcoef(n,e)[0,1])
for lo,hi in [(0,2),(2,4),(4,7),(7,12),(12,99)]:
    s=(n>=lo)&(n<hi); print(f'a15 n in [{lo},{hi}): frames {s.sum()} a15hot {n[s].sum()} a05extra {e[s].sum()}')
