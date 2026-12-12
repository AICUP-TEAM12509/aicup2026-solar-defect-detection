import json, numpy as np
from pathlib import Path
S=Path(r'C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions')
L=lambda n: json.loads((S/(n+'.json')).read_text(encoding='utf-8'))
gq,a15,gw,x1,x2=L('gq'),L('a15'),L('gw'),L('x1'),L('x2')
m4=json.load(open('D:/aicup-solar/runs/wp29c/mean-4.json',encoding='utf-8'))
d2=json.load(open('D:/aicup-solar/runs/wp46/test-obj-det.json',encoding='utf-8'))
cols=set(json.load(open('palz.json',encoding='utf-8')))
assert cols<=set(m4)
cols={k for k in cols if len(m4[k]["det"])==len(gq[k])==len(d2[k])}; print("frames", len(cols))
R=[]
for k in sorted(cols):
    for i,o in enumerate(gq[k]):
        R.append(dict(k=k,i=i,b=m4[k]['det'][i], a=d2[k][i], q=o['label']=='hotspot', a15=a15[k][i]['label']=='hotspot', hw=gw[k][i]['label']=='hotspot' and a15[k][i]['label']!='hotspot',
                      x1=x1[k][i]['label']=='hotspot' and a15[k][i]['label']!='hotspot', x2=x2[k][i]['label']=='hotspot' and a15[k][i]['label']!='hotspot'))
json.dump(R, open('bband.json','w'))
b=np.array([r['b'] for r in R]); a=np.array([r['a'] for r in R]); q=np.array([r['q'] for r in R]); hw=np.array([r['hw'] for r in R]); x1m=np.array([r['x1'] for r in R]); x2m=np.array([r['x2'] for r in R]); a15m=np.array([r['a15'] for r in R])
print('a>=.15 agrees with a15 label', ((a>=.15)==a15m).mean().round(4))
edges=[0,.02,.05,.08,.10,.12,.15,.20,.25,.35,.5,1.01]
print('b band | gq hot non-hw | hw in gq | non-gq | x1 | x2')
for lo,hi in zip(edges[:-1],edges[1:]):
    m=(b>=lo)&(b<hi); print(f'{lo:.2f}-{hi:.2f}', (m&q&~hw).sum(), (m&q&hw).sum(), (m&~q).sum(), (m&~q&x1m).sum(), (m&~q&x2m).sum())
r=(a>=.15)&(a<.25)&a15m; print('a-band .15-.25 (33%) b pct', np.percentile(b[r],[10,25,50,75,90]).round(3))
print('x1 (21.5%) b pct', np.percentile(b[x1m],[10,25,50,75,90]).round(3)); print('x2 (3.5%) b pct', np.percentile(b[x2m],[10,25,50,75,90]).round(3))
print('hw in gq (~29%) b pct', np.percentile(b[hw&q],[10,25,50,75,90]).round(3))
rem=a15m&(b<.15); print('removed in gs (~10%) a pct', np.percentile(a[rem],[10,50,90]).round(3), 'b pct', np.percentile(b[rem],[10,50,90]).round(3))
