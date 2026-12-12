import json,sys
from pathlib import Path
REPO=Path(sys.argv[1]);sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(REPO/'scripts'))
import numpy as np
from aicup_solar import ir_blob
from aicup_solar.ir_blob import _canonical,thermal_intensity
from aicup_solar.module_cls import module_quad
from aicup_solar.schema import samples_from_json
from wp12_blob_scores import read_rgb
root=Path('D:/aicup-solar/runs/wp7')
samples=[s for s in samples_from_json((root/'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
rows=[]
for s in samples:
    hot=[i.polygon for i in s.instances if i.label=='hotspot'];polys=[];lab=[]
    for i in s.instances:
        if i.label=='solar_panel' and any(i.polygon.intersection(h).area>.5*min(i.polygon.area,h.area) for h in hot):continue
        polys.append(i.polygon);lab.append(i.label=='hotspot')
    rgb=read_rgb(s);lum=thermal_intensity(rgb);sc=ir_blob.module_scores(rgb,polys)
    med=[];p90=[]
    for q in polys:
        c,_,_=_canonical(lum,module_quad(q));c=c[2:-2,2:-2];med.append(np.median(c));p90.append(np.percentile(c,90))
    med=np.array(med);p90=np.array(p90)
    def rz(v):
        if len(v)<6:return np.zeros(len(v))
        m=np.median(v);s_=max(1.4826*np.median(np.abs(v-m)),1.);return (v-m)/s_
    mz=rz(med);pz=rz(p90)
    for j in range(len(polys)):rows.append((s.group_id,int(lab[j]),float(sc['z'][j]),float(mz[j]),float(pz[j]),bool(sc['small'][j])))
json.dump(rows,open(sys.argv[2],'w'))
