import sys, numpy as np, cv2
sys.path.insert(0,'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
from pathlib import Path
from aicup_solar import ir_blob
from aicup_solar.schema import samples_from_json
ss=[s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR'][::2]
Ts=(3,4,5,6,7,8,10)
tot={}
for pal in ('INFERNO','MAGMA','HOT'):
    G=[];Y=[];Z=[];mean_used=0
    for s in ss:
        bgr=cv2.imdecode(np.fromfile(s.images['image'].uri.split('rgbfile:',1)[1],np.uint8),cv2.IMREAD_COLOR)
        g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY); fg=g>10
        bgr=cv2.applyColorMap(g,getattr(cv2,'COLORMAP_'+pal)); bgr[~fg]=0
        rgb=cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,90])[1],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        I=ir_blob.thermal_intensity(rgb); mean_used+=bool(np.abs(I-rgb.astype(np.float32).mean(2)).max()<1e-3)
        hot=[i.polygon for i in s.instances if i.label=='hotspot']; P=[];L=[]
        for i in s.instances:
            if i.label=='solar_panel' and any(i.polygon.intersection(h).area>.5*min(i.polygon.area,h.area) for h in hot): continue
            P.append(i.polygon); L.append(i.label=='hotspot')
        z=ir_blob.module_scores(rgb,P)['z']; G+=[s.group_id]*len(P); Y+=L; Z+=list(z)
    G=np.array(G);Y=np.array(Y).astype(int);Z=np.array(Z)
    print(pal,'images',len(ss),'mean-intensity used',mean_used,flush=True)
    for t in Ts:
        p=Z>=t; f=2*(p&(Y==1)).sum()/(p.sum()+Y.sum())
        fs=[2*(p&(Y==1)&(G==k)).sum()/((p&(G==k)).sum()+((Y==1)&(G==k)).sum()) for k in ('G01','G02','G03','G04')]
        tot.setdefault(t,[]).append((f,np.mean(fs)))
        print('  T',t,'pred',p.sum(),'tp',(p&(Y==1)).sum(),'F1 %.3f'%f,'per-source mean %.3f'%np.mean(fs),flush=True)
print('average over palettes:',{t:(round(np.mean([a for a,_ in v]),3),round(np.mean([b for _,b in v]),3)) for t,v in tot.items()})
