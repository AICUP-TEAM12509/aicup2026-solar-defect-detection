"""Enrich saved geometry/p with real cause vectors, CPU only, resumable by image."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from aicup_solar import module_cache,module_cls as mc,module_split as ms,provenance
from aicup_solar.causes import CAUSES,cause
from aicup_solar.schema import samples_from_json
from aicup_solar.reason_proxy import ReasonMatrix
from pipeline import representative_sentences,settings


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    torch.set_num_threads(4)
    source=a.root/'submissions/sub03/predictions.json'; samples=samples_from_json(source.read_text(encoding='utf-8'))
    provenance.lineage(samples)
    train=samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8'))
    with np.load(a.root/'reason-matrix.npz') as z: matrix=ReasonMatrix(z['texts'].tolist(),z['scores'])
    sentences,_=representative_sentences(matrix,train)
    for s in samples:
        for inst in s.instances:
            if inst.label!='solar_panel' and inst.text and sentences[(inst.label,cause(inst.label,inst.text))]!=inst.text:
                raise ValueError('Current representative differs from sub03; refusing sentence changes')
    out=a.root.parent/'wp9b'; out.mkdir(exist_ok=True); chunks=out/('exact-chunks-'+a.device);chunks.mkdir(exist_ok=True)
    raw={}; start=time.perf_counter()
    for m,label in [('EO','crack'),('IR','hotspot')]:
        names=CAUSES[label]; suffix=settings()['classifier'][m]['suffix']
        weight=a.root/'cls'/f'{m}{suffix}-cause-final.pt'; weight_hash=provenance.file_sha(weight)
        net=mc.ModuleNet(classes=len(names),pretrained=False).eval(); net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
        net=net.to(a.device)
        binary_weight=a.root/'cls'/f'{m}{suffix}-final.pt'
        binary_hash=provenance.file_sha(binary_weight)
        size=tuple(settings()['classifier'][m]['size'])
        binary=mc.ModuleNet(pretrained=False).eval(); binary.load_state_dict(torch.load(binary_weight,map_location='cpu',weights_only=True));binary=binary.to(a.device)
        for index,s in enumerate(samples):
            if s.metadata['modality']!=m:continue
            chunk=chunks/f'{index}.json'
            # Every chunk pins both geometry/p source and weights; no stale reuse.
            if not hasattr(main,'source_sha'): main.source_sha=provenance.file_sha(source)
            signature=dict(source_sha=main.source_sha,weight_sha=weight_hash,binary_sha=binary_hash,device=a.device,batch=256)
            if chunk.exists():
                saved=json.loads(chunk.read_text());
                if saved['signature']!=signature:raise ValueError('Stale cause chunk')
                raw[s.sample_id]=saved['raw'];continue
            rgb=mc.classifier_view(ms.read_rgb(s.images['image'].uri),m)
            crops=[mc.warp(rgb,np.array(i.polygon.exterior.coords[:-1]),size=size) for i in s.instances]
            values=[]; anomalies=[]
            with torch.inference_mode():
                for j in range(0,len(crops),256):
                    x=torch.from_numpy(np.stack(crops[j:j+256])).to(a.device).permute(0,3,1,2).float()/255
                    with torch.autocast('cuda',enabled=a.device=='cuda'):
                        logits=sum(net(v).float() for v in (x,x.flip(-1),x.flip(-2),x.flip(-1).flip(-2)))/4
                        binary_logits=sum(binary(v).float() for v in (x,x.flip(-1),x.flip(-2),x.flip(-1).flip(-2)))/4
                    values.extend(torch.softmax(logits,1).tolist())
                    anomalies.extend(torch.sigmoid(binary_logits[:,0]).tolist())
            record=dict(names=names,anomaly=anomalies,causes=values)
            chunk.write_text(json.dumps(dict(signature=signature,raw=record)),encoding='utf-8');raw[s.sample_id]=record
            if index%25==0: print(json.dumps(dict(index=index,modality=m,seconds=round(time.perf_counter()-start,1))),flush=True)
        del net,binary;torch.cuda.empty_cache()
    provenance.lineage(samples)
    path=out/'sub03-raw-probabilities-exact.json'
    path.write_text(module_cache.dumps(samples,raw,sentences,settings()),encoding='utf-8')
    print(json.dumps(dict(cache=str(path),seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__':main()
