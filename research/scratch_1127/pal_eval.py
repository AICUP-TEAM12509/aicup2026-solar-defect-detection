import sys, json, numpy as np, cv2
sys.path.insert(0,'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
from pathlib import Path
from aicup_solar import ir_blob
from aicup_solar.schema import samples_from_json
ss=[s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
ss=[s for s in ss if s.group_id in ('G01','G02','G03','G04')][::3]
def ap(y,s):
    o=np.argsort(-s,kind='stable'); y=y[o]; h=np.cumsum(y); return (h[y==1]/(np.flatnonzero(y==1)+1)).mean() if y.any() else float('nan')
variants={'lum':lambda rgb: cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32),
          'mean':lambda rgb: rgb.astype(np.float32).mean(2),
          'max+min':lambda rgb: (rgb.max(2).astype(np.float32)+rgb.min(2))/2,
          'curve':None}
orig=ir_blob.thermal_intensity
res={}
for pal in ('grey','INFERNO','HOT','PLASMA','MAGMA'):
    for vn,fn in variants.items():
        if pal=='grey' and vn!='lum': continue
        ir_blob.thermal_intensity = orig if fn is None else fn
        G=[];Y=[];Z=[]
        for s in ss:
            bgr=cv2.imdecode(np.fromfile(s.images['image'].uri.split('rgbfile:',1)[1],np.uint8),cv2.IMREAD_COLOR)
            if pal!='grey':
                g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY); fg=g>10
                bgr=cv2.applyColorMap(g,getattr(cv2,'COLORMAP_'+pal)); bgr[~fg]=0
                bgr=cv2.imdecode(cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,90])[1],cv2.IMREAD_COLOR)
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            hot=[i.polygon for i in s.instances if i.label=='hotspot']; P=[];L=[]
            for i in s.instances:
                if i.label=='solar_panel' and any(i.polygon.intersection(h).area>.5*min(i.polygon.area,h.area) for h in hot): continue
                P.append(i.polygon); L.append(i.label=='hotspot')
            z=ir_blob.module_scores(rgb,P)['z']; G+=[s.group_id]*len(P); Y+=L; Z+=list(z)
        G=np.array(G);Y=np.array(Y).astype(int);Z=np.array(Z)
        aps=[ap(Y[G==k],Z[G==k]) for k in ('G01','G02','G03','G04')]
        tp=((Z>=8)&(Y==1)).sum(); f1=2*tp/((Z>=8).sum()+Y.sum())
        print(pal,vn,'AP',np.round(aps,2),'macro %.3f'%np.mean(aps),'F1@8 %.3f'%f1,'pred',(Z>=8).sum(),flush=True)
