"""WP26 audit and group-held-out fusion; private artifacts stay on the data drive."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
import cv2
import numpy as np
from shapely import wkb
from sklearn.metrics import average_precision_score
from aicup_solar import detector_fusion as df,ir_blob,module_cls as mc,module_split as ms
from aicup_solar.schema import samples_from_json
from aicup_solar.merge_split import split_merged
from wp12_blob_scores import is_colour

ROOT=Path('D:/aicup-solar/runs');BASE=ROOT/'wp22/cache-gate-z6.json'
ORIGINAL=ROOT/'wp9b/sub03-raw-probabilities-exact.json';BLOB=ROOT/'wp12/test-blob-scores.json'
TRAIN=ROOT/'wp7/prepared/train.json';MODEL={'11s':ROOT/'wp25/y11s/weights/best.pt','26m':ROOT/'wp25/y26m/weights/best.pt'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,value):
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(value,indent=1,allow_nan=False,default=convert),encoding='utf-8')


def source_samples():
    train=samples_from_json(TRAIN.read_text(encoding='utf-8'))
    train=[s for s in train if s.metadata['modality']=='IR' and s.group_id in ['G01','G02','G03','G04']]
    cache=read(BASE);test=samples_from_json(cache['samples']);blob=read(BLOB)
    test=[s for s in test if s.metadata['modality']=='IR' and blob[s.sample_id]['colour']]
    return train,test,cache,blob


def selected_instances(sample,split):
    if split=='test':return list(range(len(sample.instances)))
    hot=[obj.polygon for obj in sample.instances if obj.label=='hotspot']
    return [j for j,obj in enumerate(sample.instances) if not (obj.label=='solar_panel' and any(obj.polygon.intersection(h).area>.5*min(obj.polygon.area,h.area) for h in hot))]


def render(rgb,curve):
    grey=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);fg=rgb.max(2)>10
    value=np.clip(curve[grey],0,255).astype(np.uint8);value[~fg]=0
    ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(value,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:raise ValueError('JPEG encoding failed')
    return cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)


def pin(a):
    path=a.work/'identity.json'
    if path.exists():raise FileExistsError(path)
    files=[BASE,ORIGINAL,BLOB,TRAIN,a.work/'test_palette_curve.npy',ROOT/'wp25/train.txt',ROOT/'wp25/val.txt',ROOT/'wp25/test-det-scores.json',ROOT/'wp25/test-det-scores-y26m.json',*MODEL.values()]
    sources=[Path(__file__),REPO/'src/aicup_solar/detector_fusion.py',REPO/'scripts/wp25_det_gate.py',REPO/'scripts/wp25_det_scores.py',REPO/'scripts/wp23_split_merged.py',REPO/'src/aicup_solar/merge_split.py',REPO/'src/aicup_solar/ir_blob.py',REPO/'src/aicup_solar/module_cls.py',REPO/'scripts/pipeline.py']
    spec=read(REPO/'configs/experiments/linick-wp26-audit-fusion.json');spec['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    from aicup_solar.compute import validate_spec
    validate_spec(spec);dump(REPO/'configs/experiments/linick-wp26-audit-fusion.json',spec)
    dump(path,dict(code_commit=spec['git_commit'],spec_sha256=sha(REPO/'configs/experiments/linick-wp26-audit-fusion.json'),files={str(p):sha(p) for p in files},sources={str(p.relative_to(REPO)):sha(p) for p in sources}))


def inventory(a):
    base=read(BASE);original=read(ORIGINAL);blob=read(BLOB);det=read(ROOT/'wp25/test-det-scores.json')
    samples=json.loads(base['samples'])['samples'];refs={s['sample_id']:s for s in json.loads(original['samples'])['samples']}
    mismatches=[];changed=Counter();legacy=0
    repro=read(a.work/'audit/repro-det04-cache.json');raised_rows=[]
    for s in samples:
        sid=s['sample_id'];inst=s['instances'];n=len(inst)
        if df.geometry_digest(inst)!=df.geometry_digest(refs[sid]['instances']):mismatches.append(sid)
        if s['metadata']['modality']!='IR':
            if base['raw'][sid]!=repro['raw'][sid]:raise AssertionError('EO changed')
            continue
        item=blob[sid]
        if not (len(det[sid]['det'])==len(item['z'])==len(item['small'])==len(base['raw'][sid]['anomaly'])==n):raise AssertionError('Misaligned arrays')
        legacy+='geometry_sha256' not in det[sid]
        before=np.array(base['raw'][sid]['anomaly']);after=np.array(repro['raw'][sid]['anomaly']);delta=before!=after
        if ((delta&np.array(item['small'])).any() or (not item['colour'] and delta.any())):raise AssertionError('Excluded module changed')
        changed['colour' if item['colour'] else 'grey']+=int(delta.sum())
        for j in np.flatnonzero(delta):raised_rows.append([sid,int(j)])
    if mismatches:raise AssertionError('Canonical geometry differs; see private audit')
    # Replayed export must use one class per split module; no duplicate addition.
    split=read(a.work/'audit/repro-det04-splitir-cache.json');pred=read(ROOT/'wp7/submissions/audit-wp26-repro-det04/audit-wp26-repro-det04.json')
    splitrows=json.loads(split['samples'])['samples'];duplicates=0
    for sample in splitrows:
        sid=sample['sample_id'];objects=pred[sid]
        if len(objects)!=len(sample['instances']):raise AssertionError('Export duplicated/dropped a module')
        expected=np.array(split['raw'][sid]['anomaly'])>=.1
        if sample['metadata']['modality']=='IR' and sum(o['label']=='hotspot' for o in objects)!=int(expected.sum()):raise AssertionError('Raised module not exclusively hotspot')
        keys=[json.dumps(o['points']) for o in objects];duplicates+=len(keys)-len(set(keys))
    summary=read(ROOT/'wp7/submissions/audit-wp26-repro-det04/summary.json')
    if summary['sha256']!='afef1ff9ea1a6c409b2fb656205f3fad28a022b1e05a3f5a76365140d3086b7c':raise AssertionError('Reproduction SHA differs')
    dump(a.work/'audit/raised-modules.json',raised_rows)
    dump(a.work/'audit/inventory.json',dict(images=len(samples),ir=len(blob),legacy_records=legacy,canonical_geometry_mismatches=len(mismatches),changed=dict(changed),reproduction_sha256=summary['sha256'],objects=summary['objects'],exact_duplicate_output_polygons=duplicates,checker_exit=summary['checker']['exit_code']))
    print(json.dumps(read(a.work/'audit/inventory.json')),flush=True)


def phash(bgr):
    grey=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);value=cv2.resize(grey,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    low=cv2.dct(value)[:8,:8];return np.packbits((low>np.median(low)).reshape(-1))


def leakage(a):
    lists={key:[Path(line) for line in (ROOT/f'wp25/{key}.txt').read_text(encoding='utf-8').splitlines() if line.strip()] for key in ['train','val']}
    sequences={key:{p.stem.split('_')[0] for p in paths} for key,paths in lists.items()}
    overlap=sequences['train']&sequences['val'];files=lists['train']+lists['val'];external=[];image_hash=[]
    for k,path in enumerate(files):
        image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError('External image unreadable')
        external.append(dict(path=str(path),split='train' if k<len(lists['train']) else 'val',sha256=sha(path),pixels_sha256=hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()))
        image_hash.append(phash(image))
        if k%500==0:print(json.dumps(dict(stage='external_hash',done=k,total=len(files))),flush=True)
    image_hash=np.asarray(image_hash);pop=np.array([i.bit_count() for i in range(256)])
    test=samples_from_json(read(BASE)['samples']);pairs=[];duplicates=[]
    for k,s in enumerate(test):
        rgb=ms.read_rgb(s.images['image'].uri);bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);h=phash(bgr)
        distance=pop[np.bitwise_xor(image_hash,h)].sum(1)
        own=np.flatnonzero(distance<=3)
        if len(own):
            pixels=hashlib.sha256(str(bgr.shape).encode()+bgr.tobytes()).hexdigest()
            for j in own:
                item=dict(external=external[j]['path'],test=s.sample_id,hamming=int(distance[j]),similarity=1-float(distance[j])/64,pixel_equal=pixels==external[j]['pixels_sha256'])
                pairs.append(item)
                if item['pixel_equal']:duplicates.append(item)
        if k%200==0:print(json.dumps(dict(stage='test_hash',done=k,total=len(test))),flush=True)
    exttrain={r['pixels_sha256'] for r in external if r['split']=='train'};extval={r['pixels_sha256'] for r in external if r['split']=='val'}
    dump(a.work/'audit/phash-pairs.json',pairs);dump(a.work/'audit/external-hashes.json',external)
    dump(a.work/'audit/leakage.json',dict(images={k:len(v) for k,v in lists.items()},sequences={k:len(v) for k,v in sequences.items()},sequence_overlap=sorted(overlap),external_split_pixel_duplicates=len(exttrain&extval),test_images=len(test),phash_bits=64,threshold=.95,qualifying_pairs=len(pairs),exact_decoded_pixel_duplicates=len(duplicates),limitation='Perceptual-hash screening is not proof of absence of masked/cropped duplicates; high similarity alone is not identity. Test data never used for training.'))


def common(a):
    train,test,cache,blob=source_samples();curve=np.load(a.work/'test_palette_curve.npy');frames=[]
    discrepancy=0.;small_changes=0;colour_mismatch=0
    for split,items in [('train',train),('test',test)]:
        for k,s in enumerate(items):
            indices=selected_instances(s,split);objects=[s.instances[j] for j in indices];polys=[o.polygon for o in objects]
            rgb=ms.read_rgb(s.images['image'].uri)
            if split=='train':rgb=render(rgb,curve)
            else:colour_mismatch+=is_colour(rgb)!=bool(blob[s.sample_id]['colour'])
            scores=ir_blob.module_scores(rgb,polys)
            lum=ir_blob.thermal_intensity(rgb)
            means=np.array([ir_blob._canonical(lum,mc.module_quad(poly))[0][2:-2,2:-2].mean() for poly in polys])
            center=np.median(means) if len(means) else 0.;scale=max(1.,1.4826*np.median(abs(means-center))) if len(means) else 1.
            area=np.array([p.area for p in polys]);relative_area=area/max(float(np.median(area)),1e-9) if len(area) else area
            if split=='test':
                delta=np.max(abs(np.asarray(blob[s.sample_id]['z'])-scores['z'])) if len(polys) else 0.;discrepancy=max(discrepancy,float(delta))
                small_changes+=int((scores['small']!=np.asarray(blob[s.sample_id]['small'])).sum())
                _,src=split_merged(polys);cost=np.bincount(src,minlength=len(polys))
                eligible=(np.asarray(blob[s.sample_id]['z'])<6)&~scores['small']&(np.asarray(cache['raw'][s.sample_id]['anomaly'])<.1)
            else:cost=np.ones(len(polys),int);eligible=(scores['z']<6)&~scores['small']
            frames.append(dict(sid=s.sample_id,split=split,group=s.group_id,indices=indices,labels=[o.label=='hotspot' for o in objects] if split=='train' else None,z=scores['z'],small=scores['small'],mean_z=(means-center)/scale,area_ratio=relative_area,cost=cost,eligible=eligible,tie=[hashlib.sha256((s.sample_id+o.polygon.wkb_hex).encode()).hexdigest() for o in objects],geometry_sha256=df.geometry_digest([dict(wkb=o.polygon.wkb_hex) for o in objects])))
            if k%100==0:print(json.dumps(dict(stage='common_features',split=split,done=k,total=len(items))),flush=True)
    if discrepancy>1e-5 or small_changes or colour_mismatch:raise ValueError(f'Blob/geometry/image drift: {discrepancy}, small{small_changes}, colour{colour_mismatch}')
    dump(a.work/'frames.json',frames);dump(a.work/'audit/blob-recomputed.json',dict(max_abs_z_error=discrepancy,small_mismatches=small_changes,colour_mismatches=colour_mismatch))


def collect(a):
    import torch
    from ultralytics import YOLO
    from aicup_solar.gpu_guard import require_idle
    torch.set_num_threads(4);torch.manual_seed(42)
    frames=read(a.work/'frames.json');train,test,_,_=source_samples();samples={s.sample_id:s for s in train+test};curve=np.load(a.work/'test_palette_curve.npy')
    for name,path in MODEL.items():
        output=a.work/f'detections-{name}.json'
        if output.exists():raise FileExistsError(output)
        while True:
            try:require_idle();break
            except RuntimeError as exc:print(json.dumps(dict(stage='wait_gpu',reason=str(exc),no_process_killed=True)),flush=True);time.sleep(30)
        model=YOLO(str(path));records={};started=time.perf_counter();old=read(ROOT/('wp25/test-det-scores.json' if name=='11s' else 'wp25/test-det-scores-y26m.json'));max_error=0.;threshold_changes=0
        for k,frame in enumerate(frames):
            s=samples[frame['sid']];rgb=ms.read_rgb(s.images['image'].uri)
            if frame['split']=='train':rgb=render(rgb,curve)
            bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);polys=[s.instances[j].polygon for j in frame['indices']]
            result=model.predict(bgr,conf=.02,imgsz=640,device=0,verbose=False)[0]
            boxes=result.boxes.xyxy.cpu().numpy();confidence=result.boxes.conf.cpu().numpy()
            if result.orig_shape!=(512,640) or not np.array_equal(result.orig_img,bgr):raise AssertionError('Source channel/coordinate mismatch')
            if len(boxes) and ((boxes[:,[0,2]]<0).any() or (boxes[:,[0,2]]>640).any() or (boxes[:,[1,3]]<0).any() or (boxes[:,[1,3]]>512).any()):raise AssertionError('Boxes not in original bounds')
            score,count,matches=df.associate_boxes(polys,boxes,confidence)
            records[s.sample_id]=dict(det=score,count=count,boxes=boxes,confidence=confidence,geometry_sha256=frame['geometry_sha256'],split=frame['split'])
            if frame['split']=='test':
                previous=np.array(old[s.sample_id]['det']);max_error=max(max_error,float(np.max(abs(previous-score))) if len(score) else 0.);threshold_changes+=int(((previous>=.4)!=(score>=.4)).sum())
            if k%100==0:print(json.dumps(dict(stage='detector',model=name,done=k,total=len(frames),seconds=time.perf_counter()-started)),flush=True)
        dump(output,records);dump(a.work/f'audit/detector-{name}.json',dict(seconds=time.perf_counter()-started,test_legacy_max_abs_error=max_error,det04_decision_changes=threshold_changes,orig_shape=[512,640],input='BGR ndarray from explicit RGB-to-BGR conversion',imgsz=640,conf=.02,weights_sha256=sha(path)))
        del model;gc.collect();torch.cuda.empty_cache()


def plots(a):
    _,test,_,blob=source_samples();samples={s.sample_id:s for s in test};records=read(a.work/'detections-11s.json');raised=read(a.work/'audit/raised-modules.json')
    selected=sorted({sid for sid,j in raised},key=lambda sid:hashlib.sha256(sid.encode()).hexdigest())[:5]
    canvas=[];checked=0;details=[]
    for sid in selected:
        sample=samples[sid];rgb=ms.read_rgb(sample.images['image'].uri);image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);polys=[i.polygon for i in sample.instances]
        row=records[sid];boxes=np.asarray(row['boxes']).reshape(-1,4);confidence=np.asarray(row['confidence']);_,_,matches=df.associate_boxes(polys,boxes,confidence)
        own={j for name,j in raised if name==sid}
        for j,poly in enumerate(polys):
            points=np.rint(np.asarray(poly.exterior.coords)).astype(np.int32)
            cv2.polylines(image,[points],True,(255,0,255) if j in own else (0,160,0),2 if j in own else 1)
            if j in own:
                if not any(confidence[k]>=.4 for k in matches[j]):raise AssertionError('Raised module lacks a detected center in inner90')
                checked+=1;c=np.rint(poly.centroid.coords[0]).astype(int);cv2.putText(image,f'{j}:{row["det"][j]:.2f}',tuple(c),cv2.FONT_HERSHEY_SIMPLEX,.32,(255,255,255),1)
        for b,c in zip(boxes,confidence):
            if c<.4:continue
            x0,y0,x1,y1=np.rint(b).astype(int);cv2.rectangle(image,(x0,y0),(x1,y1),(0,0,255),1);cv2.circle(image,((x0+x1)//2,(y0+y1)//2),2,(0,255,255),-1)
        path=a.work/'audit'/f'overlay-{len(canvas)+1}.png';cv2.imencode('.png',image)[1].tofile(path);canvas.append(image);details.append(dict(sample_id=sid,path=str(path),raised_modules=len(own)))
    while len(canvas)<6:canvas.append(np.zeros((512,640,3),np.uint8))
    montage=np.vstack([np.hstack(canvas[k:k+2]) for k in [0,2,4]])
    cv2.imencode('.png',montage)[1].tofile(a.work/'audit/overlay-montage.png')
    dump(a.work/'audit/plots.json',dict(selection='five distinct raised frames sorted by sample-ID SHA, independent of image appearance',frames=details,verified_centers=checked))


def arrays(a):
    frames=read(a.work/'frames.json');records={name:read(a.work/f'detections-{name}.json') for name in MODEL};result={}
    for split in ['train','test']:
        chosen=[f for f in frames if f['split']==split];parts=[];frame_id=[];group=[];labels=[];z=[];small=[];eligible=[];cost=[];tie=[];ds=[];slices=[];offset=0
        for k,f in enumerate(chosen):
            n=len(f['z']);row=[records[name][f['sid']] for name in MODEL]
            if any(r['geometry_sha256']!=f['geometry_sha256'] or len(r['det'])!=n or len(r['count'])!=n for r in row):raise ValueError('Feature geometry/order mismatch')
            parts.append(np.column_stack([row[0]['det'],row[0]['count'],row[1]['det'],row[1]['count'],f['z'],f['mean_z'],f['area_ratio']]))
            frame_id.extend([k]*n);group.extend([f['group']]*n);labels.extend(f['labels'] if split=='train' else [-1]*n);z.extend(f['z']);small.extend(f['small']);eligible.extend(f['eligible']);cost.extend(f['cost']);tie.extend(f['tie']);ds.extend(row[0]['det']);slices.append((f['sid'],offset,offset+n));offset+=n
        raw=np.concatenate(parts);result[split]=dict(x=df.relative_features(raw,frame_id),raw=raw,groups=np.array(group),labels=np.array(labels),z=np.array(z),small=np.array(small),eligible=np.array(eligible),cost=np.array(cost),tie=np.array(tie),det=np.array(ds),slices=slices)
    return result


def old_ap(y,score):
    order=np.argsort(-score,kind='stable');v=np.asarray(y)[order];tp=np.cumsum(v)
    return float(((tp/np.arange(1,len(v)+1))*v).sum()/v.sum()) if v.sum() else None


def fuse(a):
    from sklearn.linear_model import LogisticRegression
    import joblib
    data=arrays(a);train=data['train'];test=data['test'];y=train['labels'];groups=train['groups'];scores,models=df.logo_scores(train['x'],y,groups)
    capacity=int(test['cost'][test['eligible']].sum());rate=151/capacity
    controls={'blob_z':train['z'],'det11':train['det'],'det26':train['raw'][:,2],'fusion_logo':scores}
    rows={};selected={name:np.zeros(len(y),bool) for name in ['blob_quota','det_quota','fusion_quota','det04_literal']};ties={}
    for group in sorted(set(groups)):
        held=groups==group;eligible=train['eligible']&held;budget=min(int(eligible.sum()),int(np.floor(rate*eligible.sum()+.5)))
        aps={name:df.ranking_ap(y[held],values[held]) for name,values in controls.items()}
        for name,values in [('blob_quota',train['z']),('det_quota',train['det']),('fusion_quota',scores)]:selected[name]|=df.quota_selection(values,eligible,budget,tie_break=train['tie'])
        selected['det04_literal']|=eligible&(train['det']>=.4)
        precision={name:df.counted_precision(y[held],hit[held]) for name,hit in selected.items()}
        # Literal blob>=6 cannot add z<6 modules: do not fabricate a precision.
        precision['blob6_literal']=dict(count=0,tp=0,precision=None)
        union={name:float(average_precision_score(y[held],((train['z'][held]>=6)&~train['small'][held])|hit[held])) for name,hit in selected.items()}
        rows[str(group)]=dict(modules=int(held.sum()),positives=int(y[held].sum()),eligible=int(eligible.sum()),added_budget=budget,ap=aps,added=precision,union_binary_ap=union)
        ties[str(group)]=dict(det_tie_aware=aps['det11'],det_legacy_stable_order=old_ap(y[held],train['det'][held]),blob_tie_aware=aps['blob_z'],blob_legacy_stable_order=old_ap(y[held],train['z'][held]))
    macro={name:float(np.mean([r['ap'][name] for r in rows.values()])) for name in controls}
    pooled={name:df.counted_precision(y,hit) for name,hit in selected.items()}
    macro_p={name:float(np.mean([r['added'][name]['precision'] for r in rows.values() if r['added'][name]['precision'] is not None])) if any(r['added'][name]['precision'] is not None for r in rows.values()) else None for name in selected}
    ap_pass=macro['fusion_logo']>max(macro['blob_z'],macro['det11'])
    quota_pass=all(pooled['fusion_quota']['precision']>pooled[name]['precision'] and macro_p['fusion_quota']>macro_p[name] for name in ['blob_quota','det_quota'])
    literal_pass=pooled['det04_literal']['precision'] is None or pooled['fusion_quota']['precision']>pooled['det04_literal']['precision']
    eligible=bool(ap_pass and quota_pass and literal_pass)
    report=dict(groups=rows,macro_ap=macro,pooled_added=pooled,macro_added_precision=macro_p,test_budget=151,test_eligible_output_modules=capacity,rate=rate,ap_pass=ap_pass,quota_precision_pass=quota_pass,literal_precision_pass=literal_pass,eligible=eligible,notes=['Relative ranks are computed inside each image; no held labels enter feature construction, model fit or quota selection.','Literal blob6 adds no modules; compare extra-module precision with a quota-matched relaxation of blob ranking.','Detector AP is raw11s confidence (literal .4 is one operating point); quota-matched and literal added precisions both reported.','151 is a prespecified test output-count budget, not test-label or appearance-driven tuning. Split source multiplicity counts toward the test budget.','AP uses sklearn tie-aware precision/recall steps; original reference helper stable-order AP is shown separately.'])
    dump(a.work/'fusion-report.json',report);dump(a.work/'audit/ap-ties.json',ties);np.save(a.work/'logo-probabilities.npy',scores)
    final=LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42).fit(train['x'],y);joblib.dump(final,a.work/'fusion-model.joblib')
    probability=final.predict_proba(test['x'])[:,1];np.save(a.work/'test-fusion-probabilities.npy',probability)
    hit=df.quota_selection(probability,test['eligible'],151,cost=test['cost'],tie_break=test['tie']);np.save(a.work/'test-selected.npy',hit)
    if int(test['cost'][hit].sum())!=151:raise ValueError('Cannot satisfy prespecified output-count budget')
    dump(a.work/'test-decision.json',dict(raw_modules=int(hit.sum()),output_modules=int(test['cost'][hit].sum()),gate_eligible=eligible))
    print(json.dumps(dict(macro_ap=macro,pooled_added=pooled,macro_added_precision=macro_p,eligible=eligible)),flush=True)


def candidate(a):
    from aicup_solar import provenance
    from aicup_solar.schema import samples_to_json
    report=read(a.work/'fusion-report.json')
    if not report['eligible']:dump(a.work/'candidate-summary.json',dict(created=False,reason='LOGO AP/precision acceptance failed'));return
    test=arrays(a)['test'];hit=np.load(a.work/'test-selected.npy');cache=read(BASE);changed=0
    samples=samples_from_json(cache['samples']);source=dict(artifacts=provenance.artifacts([a.work/'identity.json',a.work/'fusion-model.joblib',a.work/'test-fusion-probabilities.npy',a.work/'test-selected.npy']),config_sha256=sha(REPO/'configs/experiments/linick-wp26-audit-fusion.json'),budget=151)
    samples=provenance.attach(samples,'wp26_relative_fusion',source);cache['samples']=samples_to_json(samples)
    for sid,start,stop in test['slices']:
        for j in np.flatnonzero(hit[start:stop]):cache['raw'][sid]['anomaly'][int(j)]=.999;changed+=1
    rawpath=a.work/'candidate-cache.json';splitpath=a.work/'candidate-splitir-cache.json'
    if rawpath.exists() or splitpath.exists():raise FileExistsError('Candidate cache exists')
    dump(rawpath,cache);name='cand-wp26-logo-rank151-splitir'
    for args in [[sys.executable,'-I',str(REPO/'scripts/wp23_split_merged.py'),'--cache',str(rawpath),'--out',str(splitpath)],[sys.executable,'-I',str(REPO/'scripts/pipeline.py'),'reassemble','--cache',str(splitpath),'--name',name,'--thr-eo','.1','--thr-ir','.1']]:
        run=subprocess.run(args,cwd=REPO,env=os.environ|{'CUDA_VISIBLE_DEVICES':'-1'},capture_output=True,text=True,encoding='utf-8')
        with (a.work/'candidate.log').open('a',encoding='utf-8') as f:f.write(run.stdout+'\n'+run.stderr+'\n')
        if run.returncode:raise RuntimeError(f'Candidate/checker exit{run.returncode}')
    summary=read(ROOT/f'wp7/submissions/{name}/summary.json');dump(a.work/'candidate-summary.json',dict(created=True,name=name,changed_raw_modules=changed,**summary))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','inventory','leakage','common','collect','plots','fuse','candidate']);p.add_argument('--work',type=Path,default=ROOT/'wp26');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.work.resolve().is_relative_to(REPO) or a.work.resolve().is_relative_to(Path('D:/aicup-solar/data')):p.error('Private output outside repo and raw data required')
    a.work.mkdir(parents=True,exist_ok=True);(a.work/'audit').mkdir(exist_ok=True);cv2.setNumThreads(2)
    if a.action=='pin':pin(a);return
    if a.action=='collect':
        identity=read(a.work/'identity.json')
        if any(sha(REPO/name)!=digest for name,digest in identity['sources'].items()):raise ValueError('Source changed after pin')
        if any(sha(name)!=digest for name,digest in identity['files'].items()):raise ValueError('Input changed after pin')
    {'inventory':inventory,'leakage':leakage,'common':common,'collect':collect,'plots':plots,'fuse':fuse,'candidate':candidate}[a.action](a)


if __name__=='__main__':main()
