"""CPU-only predeclared IR blob counterfactuals; original detector stays intact."""
import cv2
import numpy as np
from . import ir_blob


def noise(peaks,trim=0):
    values=np.sort(np.asarray(peaks))
    if trim and len(values)-trim>=3:values=values[:-trim]
    centre=float(np.median(values));scale=1.4826*float(np.median(abs(values-centre)))
    return centre,scale


def extract(rgb,polygons):
    lum=ir_blob.thermal_intensity(rgb);n=len(polygons);w,h=ir_blob.GRID
    hats={k:np.zeros((n,h,w),np.float32) for k in [17,31]};medians=[];spans=[];peak_xy=None
    from .module_cls import module_quad
    for i,p in enumerate(polygons):
        crop,_,_=ir_blob._canonical(lum,module_quad(p));image=np.clip(crop,0,255).astype(np.uint8)
        medians.append(float(np.median(crop[2:-2,2:-2])))
        centre=float(np.median(crop));mad=max(3.,float(np.median(abs(crop-centre))))
        _,_,stats,_=cv2.connectedComponentsWithStats((crop>centre+2*mad).astype(np.uint8),connectivity=8)
        spans.append(stats[1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])),2:4].tolist() if len(stats)>1 else [0,0])
        for kernel in hats:
            pad=kernel//2
            background=cv2.medianBlur(cv2.copyMakeBorder(image,pad,pad,pad,pad,cv2.BORDER_REFLECT),kernel)[pad:-pad,pad:-pad]
            hats[kernel][i]=cv2.GaussianBlur(crop-background.astype(np.float32),(3,3),0)
    peaks={}
    for kernel,residual in hats.items():
        if n>=ir_blob.MIN_REPEAT_MODULES:
            repeat=np.percentile(np.concatenate([residual,residual[:,::-1,::-1]]),ir_blob.REPEAT_QUANTILE,axis=0)
            cleaned=np.clip(residual-repeat,0,None)
        else:cleaned=residual
        if kernel==17:
            indices=cleaned.reshape(n,-1).argmax(1);peak_xy=np.stack([indices%w,indices//w],1)
        for border in ([0,1,2] if kernel==17 else [2]):
            mask=np.ones((h,w),bool)
            if border:
                mask[:border]=False;mask[-border:]=False;mask[:,:border]=False;mask[:,-border:]=False
            value=np.maximum(np.where(mask,cleaned,0).reshape(n,-1).max(1),0)
            peaks['base' if kernel==17 and border==2 else f'edge{border}' if kernel==17 else 'large']=value
        if kernel==17:
            mask=np.zeros((h,w),bool);mask[2:-2,2:-2]=True
            peaks['repeat']=np.where(mask,residual,0).reshape(n,-1).max(1).astype(np.float32)
    centres={};scales={}
    for key in ['base','edge0','edge1','large']:
        centres[key],scales[key]=noise(peaks[key])
    for k in [1,2]:centres[f'trim{k}'],scales[f'trim{k}']=noise(peaks['base'],k)
    medians=np.array(medians,np.float32);c,s=noise(medians)
    temp=((medians.astype(float)-c)/max(s,ir_blob.NOISE_FLOOR)).astype(np.float32) if n>=6 else np.zeros(n,np.float32)
    return dict(peaks=peaks,centres=centres,scales=scales,temp=temp,n=n,peak_xy=peak_xy,warm_span=np.array(spans))


def fallback(records,groups,key):
    eligible=[r for r in records if r['group'] in groups and r['features']['n']>=6]
    if not eligible:raise ValueError('No training images for fallback fitting')
    return tuple(float(np.percentile([r['features'][field][key] for r in eligible],75)) for field in ['centres','scales'])


def score(features,key='base',fallback_values=None,gain=0):
    pkey='base' if key.startswith('trim') else key
    if features['n']>=6:c,s=features['centres'][key],features['scales'][key]
    else:c,s=fallback_values if fallback_values is not None else (ir_blob.FALLBACK_CENTRE,ir_blob.FALLBACK_SCALE)
    z=((features['peaks'][pkey].astype(float)-c)/max(s,ir_blob.NOISE_FLOOR)).astype(np.float32)
    return np.maximum(z,features['temp']*gain) if gain else z


def cap(z,threshold,second):
    z=np.asarray(z);hit=z>=threshold
    if len(z):hit &= (np.arange(len(z))==int(np.argmax(z)))|(z>=second)
    return hit


def counts(labels,hit):
    y=np.asarray(labels,bool);hit=np.asarray(hit,bool)
    return dict(tp=int((y&hit).sum()),fp=int((~y&hit).sum()),fn=int((y&~hit).sum()))


def metrics(c):
    t,p,n=c['tp'],c['fp'],c['fn'];den=2*t+p+n
    return c|dict(precision=t/(t+p) if t+p else None,recall=t/(t+n) if t+n else None,f1=2*t/den if den else None)


def evaluate(records,scores,threshold,second,groups):
    total=dict(tp=0,fp=0,fn=0);per={}
    for r,z in zip(records,scores,strict=True):
        if r['group'] not in groups:continue
        c=counts(r['y'],cap(z,threshold,second));dest=per.setdefault(r['group'],dict(tp=0,fp=0,fn=0))
        for key in total:total[key]+=c[key];dest[key]+=c[key]
    return dict(all=metrics(total),groups={g:metrics(c) for g,c in sorted(per.items())})


def select(records,held,spec):
    """All nuisance estimates, family/parameter selection and guards exclude held."""
    train=sorted({r['group'] for r in records}-{held});parameters=spec['parameters']
    basefit=fallback(records,train,'base')
    baseline=[score(r['features'],fallback_values=basefit) for r in records]
    reference=evaluate(records,baseline,8,20,train)
    best=dict(family='base',key='base',gain=0,threshold=8,second=20,fit=basefit,training=reference)
    variants=[('base','base',0)]+[('edge',f'edge{b}',0) for b in parameters['families']['edge']]+[('broad','large',g) for g in parameters['families']['broad']]+[('trim',f'trim{k}',0) for k in parameters['families']['trim']]
    audit=[]
    for family,key,gain in variants:
        fit=fallback(records,train,key);scores=[score(r['features'],key,fit,gain) for r in records]
        for threshold in parameters['thresholds']:
            for second in parameters['second_thresholds']:
                measured=evaluate(records,scores,threshold,second,train)
                guards=all(v['fp']<=int(np.floor(1.2*reference['groups'][g]['fp']+1e-9)) for g,v in measured['groups'].items())
                if 'G02' in train:guards &= measured['groups']['G02']['f1']>=reference['groups']['G02']['f1']
                audit.append(dict(family=family,key=key,gain=gain,threshold=threshold,second=second,training_f1=measured['all']['f1'],guards=bool(guards)))
                if guards and measured['all']['f1']>best['training']['all']['f1']+1e-12:
                    best=dict(family=family,key=key,gain=gain,threshold=threshold,second=second,fit=fit,training=measured)
    return best,audit


def evaluate_uncapped(records,scores,threshold,groups):
    """Threshold every module independently; never impose an image-level count prior."""
    total=dict(tp=0,fp=0,fn=0);per={}
    for r,z in zip(records,scores,strict=True):
        if r['group'] not in groups:continue
        c=counts(r['y'],np.asarray(z)>=threshold)
        dest=per.setdefault(r['group'],dict(tp=0,fp=0,fn=0))
        for key in total:total[key]+=c[key];dest[key]+=c[key]
    return dict(all=metrics(total),groups={g:metrics(c) for g,c in sorted(per.items())})


def recall_guards(measured,reference,parameters):
    """Predeclared precision retention, normal-group FP and G02 guards."""
    retention=parameters['precision_retention']
    for current,base in [(measured['all'],reference['all'])]+[(v,reference['groups'][g]) for g,v in measured['groups'].items()]:
        if base['tp']+base['fn']:
            if base['precision'] is not None and (current['precision'] is None or current['precision']+1e-12<retention*base['precision']):return False
        elif current['fp']>int(np.floor(parameters['normal_group_fp_factor']*base['fp']+1e-9)):return False
    return ('G02' not in reference['groups'] or
            measured['groups']['G02']['f1']+1e-12>=reference['groups']['G02']['f1'])


def select_recall(records,held,spec):
    """Recall-first LOGO, no cap. Even feature/statistic computation excludes held."""
    train_records=[r for r in records if r['group']!=held]
    train=sorted({r['group'] for r in train_records});p=spec['parameters']
    basefit=fallback(train_records,train,'base')
    reference=evaluate_uncapped(train_records,[score(r['features'],fallback_values=basefit) for r in train_records],8,train)
    best=dict(family='base',key='base',gain=0,threshold=8,fit=basefit,training=reference)
    variants=[('base','base',0)]+[('edge',f'edge{b}',0) for b in p['families']['edge']]+[('broad','large',g) for g in p['families']['broad']]+[('trim',f'trim{k}',0) for k in p['families']['trim']]
    audit=[]
    def rank(m):return tuple(m['all'][key] if m['all'][key] is not None else -1 for key in ['recall','f1','precision'])
    for family,key,gain in variants:
        fit=fallback(train_records,train,key)
        for fit_values in [fit]:
            scores=[score(r['features'],key,fit_values,gain) for r in train_records]
            for threshold in p['thresholds']:
                measured=evaluate_uncapped(train_records,scores,threshold,train)
                guards=recall_guards(measured,reference,p)
                audit.append(dict(family=family,key=key,gain=gain,threshold=threshold,fit=fit_values,training=measured['all'],guards=guards))
                if guards and rank(measured)>rank(best['training']):
                    best=dict(family=family,key=key,gain=gain,threshold=threshold,fit=fit_values,training=measured)
    return best,audit
