import json, numpy as np, cv2
TE='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
s=json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json',encoding='utf-8'))
keys=[k for k,v in s.items() if v['colour']]
px=[]
for k in keys[::4]:
    rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(TE+k,np.uint8),1),cv2.COLOR_BGR2RGB).reshape(-1,3)
    px.append(rgb[rgb.max(1)>20][::7])
px=np.concatenate(px).astype(np.float32); lum=px@[.299,.587,.114]
for lo in range(20,256,12):
    m=(lum>=lo)&(lum<lo+12)
    if m.sum(): print(lo, m.sum(), px[m].mean(0).round(0), px[m].std(0).round(0))
print('frac lum>=245', (lum>=245).mean(), 'frac all three >=250', (px.min(1)>=250).mean())
