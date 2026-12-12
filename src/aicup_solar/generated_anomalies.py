"""Procedural training-only defects. Geometry and labels are synthetic proxies."""
import cv2
import numpy as np
from . import module_cls as mc

IR_TYPES=('cell','corner','string','broken','multiple','junction')
EO_TYPES=('radial','long','fragment','dirt','reflection','shadow','dropping')


def describe(crop,margin=.25):
    h,w=crop.shape[:2];mx=int(np.ceil(w*margin/(1+2*margin)));my=int(np.ceil(h*margin/(1+2*margin)))
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)[my:h-my,mx:w-mx].astype(float)
    values=gray[gray>10]
    if not len(values):return dict(delta=0.,area=0.,contrast=0.,line_width=1.)
    med=np.median(values);mad=max(float(np.median(abs(values-med))),1.)
    residual=cv2.morphologyEx(gray.astype(np.uint8),cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8)).astype(float)
    line=(residual>max(3,float(np.quantile(residual,.95))))&(gray>10)
    distance=cv2.distanceTransform(line.astype(np.uint8),cv2.DIST_L2,3)
    width=float(2*np.median(distance[line])*96/min(h,w)) if line.any() else 1.
    return dict(delta=float((np.percentile(values,95)-med)/mad),area=float(np.mean(values>med+2*mad)),contrast=float(np.percentile(values,95)-np.percentile(values,5)),line_width=width)


def fit_parameters(records,groups,modality,synthetic_only=False):
    """Caller passes only training groups; synthetic-only never reads positives."""
    permitted=set(groups)
    records=[r for r in records if r.get('modality',modality)==modality]
    pool=[r for r in records if r['group'] in permitted and (not r['positive'] if synthetic_only else r['positive'])]
    if not pool:pool=[r for r in records if r['group'] in permitted and not r['positive']]
    if not pool:raise ValueError('No permitted calibration records')
    def interval(key,low,high):
        a,b=np.quantile([r[key] for r in pool],[.1,.9]);return [float(np.clip(a,low,high)),float(np.clip(max(a,b),low,high))]
    widths=interval('line_width',.4,3) if 'line_width' in pool[0] else [.4,1.8]
    if widths[1]-widths[0]<1e-6:widths=[max(.4,widths[0]*.75),min(3,widths[1]*1.25)]
    return dict(modality=modality,delta=interval('delta',.5,15),area=interval('area',.015,.45),contrast=interval('contrast',8,180),line_width=widths,
                groups=sorted(permitted),calibration_count=len(pool),synthetic_only=synthetic_only,
                calibration_source='normal-only' if synthetic_only else 'training-positive distribution, normal fallback')


def render(crop,modality,rng,parameters,kind=None,margin=.25):
    """Render BEFORE thermal ranking. Return RGB, soft mask and synthetic label."""
    if modality not in ['EO','IR']:raise ValueError('Unknown modality')
    choices=IR_TYPES if modality=='IR' else EO_TYPES
    kind=kind or choices[int(rng.integers(len(choices)))]
    if kind not in choices:raise ValueError('Unknown generation type')
    h,w=crop.shape[:2];mx=w*margin/(1+2*margin);my=h*margin/(1+2*margin)
    yy,xx=np.mgrid[:h,:w];inside=(xx>=mx)&(xx<=w-1-mx)&(yy>=my)&(yy<=h-1-my)
    mask=np.zeros((h,w),np.uint8);x0,y0=int(np.ceil(mx)),int(np.ceil(my));iw,ih=w-2*x0,h-2*y0
    cx=int(rng.integers(x0,max(x0+1,x0+iw)));cy=int(rng.integers(y0,max(y0+1,y0+ih)))
    area=float(rng.uniform(*parameters['area']));scale=np.sqrt(area)
    if modality=='IR':
        if kind=='junction':cx=w//2;cy=y0+max(1,ih//30);axes=(max(1,iw//45),max(1,ih//25))
        elif kind=='string':
            band=float(rng.choice([1/6,.5,5/6]))
            if rng.random()<.5:axes=(max(2,iw//2),max(2,ih//6));cx=w//2;cy=y0+int(ih*band)
            else:axes=(max(2,iw//6),max(2,ih//2));cx=x0+int(iw*band);cy=h//2
        elif kind=='corner':cx=x0+int(rng.choice([.1,.9])*iw);cy=y0+int(rng.choice([.1,.9])*ih);axes=(max(2,int(iw*scale/2)),max(2,int(ih*scale/2)))
        else:axes=(max(2,int(iw*scale/2)),max(2,int(ih*scale/2)))
        if kind=='broken':
            angles=np.sort(rng.uniform(0,2*np.pi,9));r=rng.uniform(.4,1.,9)
            pts=np.c_[cx+np.cos(angles)*axes[0]*r,cy+np.sin(angles)*axes[1]*r].astype(np.int32);cv2.fillPoly(mask,[pts],255)
        else:
            for k in range(int(rng.integers(2,6)) if kind=='multiple' else 1):
                center=(cx,cy) if not k else (int(rng.integers(x0,x0+iw)),int(rng.integers(y0,y0+ih)))
                cv2.ellipse(mask,center,axes,0,0,360,255,-1)
        positive=kind!='junction'
    else:
        positive=kind in EO_TYPES[:3]
        width=max(1,int(round(min(h,w)/96*rng.uniform(*parameters.get('line_width',[.4,1.8])))))
        if kind=='fragment':
            angles=np.sort(rng.uniform(0,2*np.pi,9));radius=rng.uniform(.5,1.,9)
            pts=np.c_[cx+np.cos(angles)*iw*scale*.5*radius,cy+np.sin(angles)*ih*scale*.5*radius].astype(np.int32)
            cv2.fillPoly(mask,[pts],100);cv2.polylines(mask,[pts],True,255,width)
            for point in pts[::2]:cv2.line(mask,(cx,cy),tuple(point),255,width)
        elif positive:
            arms=1 if kind=='long' else int(rng.integers(5,11))
            for k in range(arms):
                angle=float(rng.uniform(0,2*np.pi));length=iw*rng.uniform(.25,.85)
                ts=np.linspace(0,1,7);pts=np.c_[cx+np.cos(angle)*length*ts,cy+np.sin(angle)*length*ts]
                pts[1:]+=rng.normal(0,max(1,ih*.025),pts[1:].shape);cv2.polylines(mask,[pts.astype(np.int32)],False,255,width)
            if kind=='radial':
                for radius in [iw*.08,iw*.16,iw*.25]:cv2.ellipse(mask,(cx,cy),(max(1,int(radius)),max(1,int(radius*.6))),float(rng.uniform(0,180)),0,float(rng.uniform(120,350)),255,width)
        elif kind=='shadow':cv2.rectangle(mask,(cx-iw//3,y0),(cx+iw//3,y0+ih),255,-1)
        elif kind=='dropping':
            for _ in range(4):cv2.ellipse(mask,(cx+int(rng.normal(0,iw*.02)),cy+int(rng.normal(0,ih*.03))),(max(2,int(iw*scale/8)),max(2,int(ih*scale/6))),float(rng.uniform(0,180)),0,360,255,-1)
        elif kind=='reflection':cv2.ellipse(mask,(cx,cy),(max(2,int(iw*scale)),max(2,int(ih*scale/5))),float(rng.uniform(-30,30)),0,360,255,-1)
        else:cv2.ellipse(mask,(cx,cy),(max(2,int(iw*scale/2)),max(2,int(ih*scale/2))),float(rng.uniform(0,180)),0,360,255,-1)
    sigma=float(rng.uniform(.4,2)*min(h,w)/96)
    if modality=='EO' and kind in ['shadow','reflection']:sigma=max(sigma,min(h,w)*.04)
    alpha=cv2.GaussianBlur(mask.astype(np.float32)/255,(0,0),sigma)*inside
    alpha[crop.max(2)<=10]=0
    value=crop.astype(np.float32);gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(float);pixels=gray[inside&(gray>10)]
    med=float(np.median(pixels)) if len(pixels) else 0.;mad=max(float(np.median(abs(pixels-med))),1.) if len(pixels) else 1.
    if modality=='IR':value+=alpha[...,None]*mad*float(rng.uniform(*parameters['delta']))
    else:
        contrast=float(rng.uniform(*parameters['contrast']))
        sign=1 if kind in ['reflection','dropping'] or (positive and rng.random()<.5) else -1
        value+=sign*alpha[...,None]*contrast
    return np.rint(value).clip(0,255).astype(np.uint8),alpha,dict(kind=kind,positive=positive,synthetic=True)


def inject_frame(image,quad,modality,rng,parameters,size,kind=None,margin=.25):
    """Canonical drawing -> inverse warp into source frame -> normal preprocessing.

    Recomputing whole-frame ranking preserves global thermal context exactly.
    Expensive offline generation is intentional; no equalized-pixel injection.
    """
    q=np.asarray(quad,np.float32)
    if np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3])<np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]):q=np.roll(q,1,axis=0)
    original=mc.warp(image,q,size=size,margin=margin);paint,alpha,meta=render(original,modality,rng,parameters,kind,margin)
    h,w=size;mx=w*margin/(1+2*margin);my=h*margin/(1+2*margin)
    dest=np.array([[mx,my],[w-1-mx,my],[w-1-mx,h-1-my],[mx,h-1-my]],np.float32)
    matrix=cv2.getPerspectiveTransform(dest,q)
    changed=(alpha>0).astype(np.float32)
    overlay=cv2.warpPerspective((paint.astype(np.float32)-original)*changed[...,None],matrix,(image.shape[1],image.shape[0]))
    altered=np.rint(image.astype(np.float32)+overlay).clip(0,255).astype(np.uint8)
    crop=mc.warp(mc.classifier_view(altered,modality),q,size=size,margin=margin)
    return crop,meta
