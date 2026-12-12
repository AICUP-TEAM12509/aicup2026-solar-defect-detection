import sys, json, numpy as np, cv2
sys.path.insert(0,'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
from aicup_solar import module_cache, ir_blob
from aicup_solar.palette_manifold import restore_curve
from pathlib import Path
samples,raw,_,_=module_cache.loads(Path('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json').read_text(encoding='utf-8'))
by={s.sample_id:s for s in samples}
s=by['test/IR/image/test_621.jpg']
rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(s.images['image'].uri.split('rgbfile:',1)[1],np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
r,meta=restore_curve(rgb); print(meta, r.dtype, r.min(), r.max())
I=ir_blob.thermal_intensity(rgb)
sc=ir_blob.module_scores(rgb,[i.polygon for i in s.instances])
ex=sc['excess']; print('n',len(ex),'median',np.median(ex),'mad',np.median(np.abs(ex-np.median(ex))),'sorted top',np.sort(ex)[-15:].round(1))
# pixel values around known blob at (513,680)/1.5
for (x,y) in [(342,453),(125,357),(240,218)]:
    print((x,y),'rgb',rgb[y,x],'I',I[y-1:y+2,x-1:x+2].mean().round(1),'nearby I', I[y-20,x], I[y+0,x-15], 'lum', cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)[y,x])
g=np.clip(I,0,255).astype(np.uint8)
cv2.imwrite('viz/restored621.png',cv2.resize(g,None,fx=1.5,fy=1.5))
