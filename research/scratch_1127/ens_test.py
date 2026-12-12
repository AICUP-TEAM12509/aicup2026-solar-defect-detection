import json,numpy as np
H='C:/Users/李尼克/AppData/Local/Temp/claude/4cfb0eafb46be2f4/833bfa02-a90b-4fec-9c61-81a3d2200feb/scratchpad/'
a=json.load(open('D:/aicup-solar/runs/wp25/test-det-scores.json'));b=json.load(open('D:/aicup-solar/runs/wp25/test-det-scores-y26m.json'));bl=json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json'))
ks=[k for k in a if a[k]['colour']]
s=np.concatenate([a[k]['det'] for k in ks]);m=np.concatenate([b[k]['det'] for k in ks]);z=np.concatenate([bl[k]['z'] for k in ks]);sm=np.concatenate([bl[k]['small'] for k in ks]).astype(bool)
e=(s+m)/2
for name,v in (('y11s',s),('y26m',m),('mean',e)):
    print(name,{t:int(((v>=t)&(z<6)&~sm).sum()) for t in (.25,.3,.35,.4,.5)})
r=json.load(open(H+'det_eval_y11s.json'))['pal'];y=np.array(r['y']);d=np.array(r['det']);zz=np.array(r['z'])
for t in (.3,.4): add=(d>=t)&(zz<6); print('train-pal y11s add@%.1f n %d P %.2f'%(t,add.sum(),y[add].mean()))
