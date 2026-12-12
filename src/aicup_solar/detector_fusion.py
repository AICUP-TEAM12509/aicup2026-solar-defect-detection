"""Module-level detector association and relative-only WP26 fusion utilities."""
import hashlib
import json

import numpy as np
from scipy.stats import rankdata
from shapely import affinity
from shapely.geometry import Point


def geometry_digest(instances):
    """Order-sensitive digest; accepting equal array lengths is insufficient."""
    return hashlib.sha256(b'\0'.join(bytes.fromhex(i['wkb']) for i in instances)).hexdigest()


def associate_boxes(polygons, boxes, confidence):
    boxes=np.asarray(boxes,float).reshape(-1,4);confidence=np.asarray(confidence,float)
    if confidence.shape!=(len(boxes),) or not np.isfinite(boxes).all() or not np.isfinite(confidence).all():
        raise ValueError('Invalid detector boxes/confidence')
    if (confidence<0).any() or (confidence>1).any() or (boxes[:,2:]<boxes[:,:2]).any():
        raise ValueError('Invalid detector box ordering or confidence range')
    centers=[Point(*xy) for xy in (boxes[:,:2]+boxes[:,2:])/2]
    maximum=np.zeros(len(polygons));count=np.zeros(len(polygons),int);matches=[]
    for j,poly in enumerate(polygons):
        inner=affinity.scale(poly,.9,.9)
        own=[k for k,pt in enumerate(centers) if inner.contains(pt)]
        matches.append(own);count[j]=len(own)
        if own:maximum[j]=float(confidence[own].max())
    return maximum,count,matches


def apply_gate(cache,detector,blob,threshold,*,reference=None):
    """Validate before any mutation; legacy scores need a canonical row reference.

    No metadata is inserted into cache, preserving byte-identical old outputs.
    New detector records carry geometry fingerprints. Legacy confidence files
    remain auditable only through explicit reference + detector recomputation.
    """
    if not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('Threshold must be within[0,1]')
    rows=json.loads(cache['samples'])['samples'];samples={s['sample_id']:s for s in rows}
    if len(samples)!=len(rows) or set(cache['raw'])!=set(samples):raise ValueError('Cache sample IDs mismatch')
    ir={sid for sid,s in samples.items() if s['metadata']['modality']=='IR'}
    if set(detector)!=ir or set(blob)!=ir:raise ValueError('Detector/blob must cover exactly IR IDs')
    refs={s['sample_id']:s for s in json.loads(reference['samples'])['samples']} if reference is not None else {}
    plan=[];raised=0
    for sid in sorted(ir):
        sample=samples[sid];n=len(sample['instances']);item=detector[sid];b=blob[sid]
        if not all(type(v) is bool for v in b['small']):raise ValueError(f'{sid}: invalid small flags')
        scores=np.asarray(item['det'],float);z=np.asarray(b['z'],float);small=np.asarray(b['small'],bool)
        anomaly=np.asarray(cache['raw'][sid]['anomaly'],float)
        if any(v.shape!=(n,) for v in [scores,z,small,anomaly]):raise ValueError(f'{sid}: module count/order mismatch')
        if small.dtype!=np.bool_ or type(item['colour']) is not bool or type(b['colour']) is not bool:raise ValueError(f'{sid}: invalid flags')
        if item['colour']!=b['colour']:raise ValueError(f'{sid}: colour flags disagree')
        if not all(np.isfinite(v).all() for v in [scores,z,anomaly]) or (scores<0).any() or (scores>1).any() or (anomaly<0).any() or (anomaly>1).any():raise ValueError(f'{sid}: invalid score')
        identity=geometry_digest(sample['instances'])
        if 'geometry_sha256' in b:
            if b['geometry_sha256']!=identity:raise ValueError(f'{sid}: blob geometry fingerprint differs')
        elif sid not in refs or geometry_digest(refs[sid]['instances'])!=identity:
            raise ValueError(f'{sid}: legacy blob needs identical canonical reference geometry')
        if 'geometry_sha256' in item:
            if item['geometry_sha256']!=identity:raise ValueError(f'{sid}: detector geometry fingerprint differs')
        elif sid not in refs or geometry_digest(refs[sid]['instances'])!=identity:
            raise ValueError(f'{sid}: legacy detector needs identical canonical reference geometry')
        if item['colour']:
            indices=np.flatnonzero((scores>=threshold)&~small&(anomaly<.999))
            raised+=int((anomaly[indices]<.1).sum());plan.append((sid,indices))
    for sid,indices in plan:
        for i in indices:cache['raw'][sid]['anomaly'][int(i)]=.999
    return raised


def relative_features(raw,frames):
    raw=np.asarray(raw,float);frames=np.asarray(frames)
    if raw.ndim!=2 or len(raw)!=len(frames) or not np.isfinite(raw).all():raise ValueError('Invalid feature matrix')
    result=np.zeros_like(raw)
    for frame in np.unique(frames):
        own=np.flatnonzero(frames==frame)
        for j in range(raw.shape[1]):result[own,j]=(rankdata(raw[own,j],method='average')-.5)/len(own)
    return result


def quota_selection(score,eligible,budget,*,cost=None,tie_break=None):
    """Stable top score under an exact prespecified integer object budget.

    A split source may cost two output modules. Skip only items too expensive
    for the remaining budget; deterministic input order resolves score ties.
    """
    score=np.asarray(score,float);eligible=np.asarray(eligible,bool)
    cost=np.ones(len(score),int) if cost is None else np.asarray(cost)
    if score.shape!=eligible.shape or cost.shape!=score.shape or not np.isfinite(score).all():raise ValueError('Invalid quota inputs')
    if type(budget) is not int or budget<0 or not np.issubdtype(cost.dtype,np.integer) or (cost<=0).any():raise ValueError('Invalid quota costs')
    hit=np.zeros(len(score),bool);remaining=budget
    tie_break=np.arange(len(score)) if tie_break is None else np.asarray(tie_break)
    if tie_break.shape!=score.shape:raise ValueError('Invalid tie keys')
    order=np.flatnonzero(eligible);order=order[np.lexsort((tie_break[order],-score[order]))]
    for j in order:
        if cost[j]<=remaining:hit[j]=True;remaining-=int(cost[j])
        if remaining==0:break
    return hit


def counted_precision(labels,hit):
    labels=np.asarray(labels,bool);hit=np.asarray(hit,bool);n=int(hit.sum());tp=int((labels&hit).sum())
    return dict(count=n,tp=tp,precision=tp/n if n else None)


def logo_scores(features,labels,groups):
    from sklearn.linear_model import LogisticRegression
    features=np.asarray(features,float);labels=np.asarray(labels,int);groups=np.asarray(groups)
    if len(features)!=len(labels) or labels.shape!=groups.shape:raise ValueError('LOGO inputs differ')
    out=np.full(len(labels),np.nan);models={}
    for group in sorted(set(groups)):
        held=groups==group
        if len(np.unique(labels[~held]))!=2:raise ValueError('LOGO training needs both classes')
        model=LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42)
        model.fit(features[~held],labels[~held]);out[held]=model.predict_proba(features[held])[:,1];models[str(group)]=model
    return out,models


def ranking_ap(labels,scores):
    from sklearn.metrics import average_precision_score
    labels=np.asarray(labels,bool);scores=np.asarray(scores,float)
    if labels.shape!=scores.shape or not np.isfinite(scores).all():raise ValueError('Invalid AP input')
    return float(average_precision_score(labels,scores)) if labels.any() else None


def mean_score_records(left,right):
    """Elementwise confidence mean with complete geometry/shape validation."""
    import re
    if set(left)!=set(right):raise ValueError('sample ids differ')
    output={}
    for sid in left:
        u,v=left[sid],right[sid];identity=u.get('geometry_sha256')
        if not isinstance(identity,str) or re.fullmatch('[0-9a-fA-F]{64}',identity) is None or identity!=v.get('geometry_sha256'):
            raise ValueError(f'geometry mismatch {sid}')
        n=len(u['det'])
        for item in [u,v]:
            scores=np.asarray(item['det'],float)
            if scores.shape!=(n,) or len(item['count'])!=n or any(type(c) is not int or c<0 for c in item['count']):raise ValueError(f'array/count mismatch {sid}')
            if not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():raise ValueError(f'invalid confidence {sid}')
            if type(item['colour']) is not bool or type(item['n_boxes']) is not int or item['n_boxes']<0 or any(c>item['n_boxes'] for c in item['count']):raise ValueError(f'invalid metadata {sid}')
        if u['colour']!=v['colour']:raise ValueError(f'colour mismatch {sid}')
        output[sid]=dict(det=[(p+q)/2 for p,q in zip(u['det'],v['det'])],count=[max(p,q) for p,q in zip(u['count'],v['count'])],colour=u['colour'],n_boxes=max(u['n_boxes'],v['n_boxes']),geometry_sha256=identity)
    return output
