import json,numpy as np
H='C:/Users/李尼克/AppData/Local/Temp/claude/4cfb0eafb46be2f4/833bfa02-a90b-4fec-9c61-81a3d2200feb/scratchpad/'
r={m:json.load(open(H+f'det_eval_{m}.json'))['pal'] for m in ('y11s','y26m')}
y=np.array(r['y11s']['y']);z=np.array(r['y11s']['z']);s=np.array(r['y11s']['det']);m=np.array(r['y26m']['det'])
a=json.load(open('D:/aicup-solar/runs/wp25/test-det-scores.json'));b=json.load(open('D:/aicup-solar/runs/wp25/test-det-scores-y26m.json'));bl=json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json'))
ks=[k for k in a if a[k]['colour']]
S=np.concatenate([a[k]['det'] for k in ks]);M=np.concatenate([b[k]['det'] for k in ks]);Z=np.concatenate([bl[k]['z'] for k in ks])
rules={'s>=.4':lambda s,m:s>=.4,'m>=.4':lambda s,m:m>=.4,'s>=.4|m>=.4':lambda s,m:(s>=.4)|(m>=.4),'s>=.3&m>=.3':lambda s,m:(s>=.3)&(m>=.3),'s>=.25&m>=.25':lambda s,m:(s>=.25)&(m>=.25),'s>=.2&m>=.2':lambda s,m:(s>=.2)&(m>=.2),'mean>=.3':lambda s,m:(s+m)/2>=.3,'mean>=.35':lambda s,m:(s+m)/2>=.35}
for k,f in rules.items():
    add=f(s,m)&(z<6); p=y[add].mean(); n=int((f(S,M)&(Z<6)).sum())
    print(f'{k:14s} trainpal n {add.sum():4d} P {p:.2f} | test adds {n:4d} | test gain proxy {n*(p-.15):6.1f}')
