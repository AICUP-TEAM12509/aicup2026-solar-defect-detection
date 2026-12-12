"""Threshold diagnostics, not an assertion of unseen-scene precision."""
import numpy as np


def curve(y,p,thresholds):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);thresholds=np.asarray(thresholds,float)
    if y.shape!=p.shape or not np.isfinite(p).all() or not np.isin(y,[0,1]).all():raise ValueError('Invalid calibration inputs')
    order=np.argsort(p,kind='stable');prefix=np.r_[0,np.cumsum(y[order])]
    index=np.searchsorted(p[order],thresholds,side='left');pred=len(p)-index;tp=int(y.sum())-prefix[index]
    precision=np.divide(tp,pred,out=np.zeros_like(tp,dtype=float),where=pred>0)
    recall=np.divide(tp,int(y.sum()),out=np.zeros_like(tp,dtype=float),where=int(y.sum())>0)
    f1=np.divide(2*tp,int(y.sum())+pred,out=np.zeros_like(tp,dtype=float),where=(int(y.sum())+pred)>0)
    return dict(precision=precision,recall=recall,f1=f1,pred=pred,tp=tp)


def summary(y,p):
    candidates=np.unique(p);c=curve(y,p,candidates)
    def record(index):
        if index is None:return None
        t=float(candidates[index]);lower=np.asarray(p)[np.asarray(p)<t]
        return dict(threshold=t,identical_prediction_interval_lower=float(lower.max()) if len(lower) else 0.,
                    precision=float(c['precision'][index]),recall=float(c['recall'][index]),f1=float(c['f1'][index]),pred=int(c['pred'][index]))
    best=int(np.flatnonzero(c['f1']>=c['f1'].max()-1e-12)[-1]) if len(candidates) else None
    feasible=np.flatnonzero((c['precision']>=.9)&(c['recall']>0))
    p90=int(feasible[np.argmax(c['recall'][feasible])]) if len(feasible) else None
    return dict(best_f1=record(best),precision90=record(p90))


def compromise(source_y,source_p,proxy_y,proxy_p):
    candidates=np.unique(np.r_[source_p,proxy_p]);a=curve(source_y,source_p,candidates);b=curve(proxy_y,proxy_p,candidates)
    worst=np.minimum(a['f1'],b['f1']);valid=np.flatnonzero((a['precision']>=.9)&(b['precision']>=.9)&(a['recall']>0)&(b['recall']>0))
    eligible=valid if len(valid) else np.arange(len(candidates))
    best=int(eligible[np.flatnonzero(worst[eligible]>=worst[eligible].max()-1e-12)[-1]])
    def record(index):
        return dict(threshold=float(candidates[index]),source={k:float(a[k][index]) for k in ['precision','recall','f1']},
                    proxy={k:float(b[k][index]) for k in ['precision','recall','f1']})
    balanced=int(np.flatnonzero(worst>=worst.max()-1e-12)[-1])
    return record(best)|dict(precision90_both_feasible=bool(len(valid)),balanced=record(balanced))
