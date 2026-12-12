"""Label-free within-image thermal evidence. Display ranks are not temperatures."""
import cv2
import numpy as np
from . import module_cls as mc
from .thermal_palette import undo_palette


def robust_heat(features,pixel_counts):
    features=np.asarray(features,float)
    if features.ndim!=2 or features.shape[1]!=3 or not np.isfinite(features).all():raise ValueError('Expected finite N x 3 thermal features')
    if not len(features):return np.zeros(0),np.empty((0,3))
    visible=np.asarray(pixel_counts)>0
    if visible.sum()<2:return np.zeros(len(features)),np.zeros_like(features)
    median=np.median(features[visible],axis=0);mad=np.median(abs(features[visible]-median),axis=0)*1.4826
    # Resolution-based floor for area, one rank level for intensity; no labels.
    floor=np.array([1.,1.,1/max(1,float(np.median(pixel_counts)))])
    z=(features-median)/np.maximum(mad,floor)
    z[~visible]=0
    positive=np.clip(z,0,20)
    return positive.mean(1),z


def thermal_features(rgb,quads,size=(96,160)):
    restored,metadata=undo_palette(rgb)
    valid=metadata['palette'] in ['gray','hot','inferno']
    if not valid:
        return np.zeros(len(quads)),np.zeros((len(quads),3)),np.zeros((len(quads),3)),metadata|dict(valid_monotonic=False,usable_relative=False,modules=len(quads),note='Nonmonotonic/unknown: no thermal interpretation')
    view=mc.classifier_view(restored,'IR');features=[];counts=[]
    for quad in quads:
        crop=mc.warp(view,quad,size=size,margin=0);gray=crop[...,0];foreground=gray>10;values=gray[foreground]
        counts.append(int(foreground.sum()))
        if not len(values):features.append([0.,0.,0.]);continue
        med=float(np.median(values));mad=max(float(np.median(abs(values.astype(float)-med))),1.)
        bright=((gray>med+2*mad)&foreground).astype(np.uint8)
        n,labels,stats,centers=cv2.connectedComponentsWithStats(bright,connectivity=8)
        area=float(stats[1:,cv2.CC_STAT_AREA].max()/len(values)) if n>1 else 0.
        features.append([float(values.mean()),float(np.percentile(values,95)),area])
    features=np.asarray(features,float).reshape(-1,3);score,z=robust_heat(features,counts)
    metadata=metadata|dict(valid_monotonic=valid,usable_relative=bool(valid and sum(n>0 for n in counts)>1),modules=len(quads),note='Unknown/nonmonotonic LUT or no visible peers must bypass thermal fusion')
    return score,features,z,metadata


def heat_probability(score):
    # Fixed robust-z reference, not a fitted probability or physical temperature.
    return 1/(1+np.exp(-np.clip(np.asarray(score,float)-3,-60,60)))


def fuse_probability(classifier,heat,weight,valid=True):
    classifier=np.asarray(classifier,float)
    if not 0<=weight<=1:raise ValueError('Fusion weight must be in [0,1]')
    if not valid or weight==0:return classifier.copy()
    rule=heat_probability(heat)
    if weight==1:return rule
    p=np.clip(classifier,1e-12,1-1e-12);r=np.clip(rule,1e-12,1-1e-12)
    logit=(1-weight)*np.log(p/(1-p))+weight*np.log(r/(1-r))
    return 1/(1+np.exp(-np.clip(logit,-60,60)))


def training_weight(classifier,heat,labels,train_indices,valid=None):
    """Fit only on supplied training rows, conservative ties favour classifier.

    The caller must use an outer-held-out classifier. Its training probabilities
    are in-sample; the outer source is still untouched, and this limitation is
    recorded rather than silently using other OOF models trained on that source.
    """
    from sklearn.metrics import average_precision_score
    index=np.asarray(train_indices,int);p=np.asarray(classifier)[index];h=np.asarray(heat)[index];y=np.asarray(labels)[index]
    ok=np.ones(len(index),bool) if valid is None else np.asarray(valid,bool)[index]
    grid=[0,.1,.25,.5,.75,1.];rows=[]
    if not len(y) or len(np.unique(y))<2:return 0.,[]
    for weight in grid:
        prediction=fuse_probability(p,h,weight);prediction[~ok]=p[~ok]
        rows.append(dict(weight=weight,training_ap=float(average_precision_score(y,prediction))))
    best=max(r['training_ap'] for r in rows)
    return next(r['weight'] for r in rows if r['training_ap']>=best-1e-12),rows
