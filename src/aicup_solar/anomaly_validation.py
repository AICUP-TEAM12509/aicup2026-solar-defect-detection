"""Training-only anomaly-source and ordered-frame validation contracts."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve


def source_splits(samples, modality, groups=None):
    own=[i for i,s in enumerate(samples) if s.metadata['modality']==modality]
    if groups is None:groups=sorted({samples[i].group_id for i in own if any(x.label!='solar_panel' for x in samples[i].instances)})
    else:
        groups=sorted(set(groups))
        if not set(groups)<={samples[i].group_id for i in own}:raise ValueError('Unknown held-out source group')
    return [(g,[i for i in own if samples[i].group_id!=g],[i for i in own if samples[i].group_id==g]) for g in groups]


def ordered_split(samples,modality,order=None,allow_anonymous_proxy=False):
    if order is None and not allow_anonymous_proxy:
        raise ValueError('True chronological order is unavailable; provide order or explicitly allow anonymous proxy')
    train=[];val=[]
    own=[i for i,s in enumerate(samples) if s.metadata['modality']==modality]
    for group in sorted({samples[i].group_id for i in own}):
        indices=[i for i in own if samples[i].group_id==group]
        indices.sort(key=lambda i: order[samples[i].metadata['frame_id']] if order is not None else samples[i].metadata['frame_id'])
        cut=int(len(indices)*.7)
        if not 0<cut<len(indices):raise ValueError('Insufficient frames for ordered split')
        train.extend(indices[:cut]);val.extend(indices[cut:])
    return train,val


def binary_metrics(y,p):
    y=np.asarray(y);p=np.asarray(p,float)
    if y.shape!=p.shape or not np.isfinite(p).all():raise ValueError('Invalid binary predictions')
    positive=int(y.sum());negative=int((y==0).sum())
    if not positive or not negative:
        return dict(positives=positive,negatives=negative,ap=None,auc=None,recall_at_precision90=None,threshold90=None)
    precision,recall,threshold=precision_recall_curve(y,p)
    valid=np.flatnonzero((precision[:-1]>=.9)&(recall[:-1]>0))
    best=int(valid[np.argmax(recall[valid])]) if len(valid) else None
    return dict(positives=positive,negatives=negative,ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)),
        recall_at_precision90=float(recall[best]) if best is not None else 0.,threshold90=float(threshold[best]) if best is not None else None)
