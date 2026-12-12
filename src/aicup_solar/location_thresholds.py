"""Exact localization threshold curves; official geometry rules stay delegated.

Only a prediction's class changes at a threshold. Per-prediction precision before
duplicate suppression is static; recall chooses the largest intersection among
the currently included predictions. Sweep prefixes preserve both rules, including
original-order intersection ties, rather than pretending TIoU is binary F1.
"""
import numpy as np
import shapely
from .official_scoring import class_image


def _prefixes(gt,pred,prob,descending):
    n=len(pred);m=len(gt);r=np.zeros(n+1);s=np.zeros(n+1)
    ordered=np.argsort(-prob if descending else prob,kind='stable')
    if not m or not n:return ordered,r,s
    ga=np.array([x.polygon.area for x in gt]);pa=np.array([x.polygon.area for x in pred])
    intersection=shapely.area(shapely.intersection(np.array([x.polygon for x in gt],object)[:,None],np.array([x.polygon for x in pred],object)[None,:]))
    full=class_image(gt,pred);raw=full['precision'].copy();assignment=intersection.argmax(0)
    # Full-set suppression hides lower-scoring duplicates. Recover their static
    # precision from the same official rule with just that one prediction.
    for j in np.flatnonzero((raw==0)&(intersection.max(0)>0)):
        raw[j]=class_image(gt,[pred[j]])['precision'][0]
    best_intersection=np.zeros(m);best_index=np.full(m,n,int);recall=np.zeros(m);best_precision=np.zeros(m)
    for k,j in enumerate(ordered,1):
        i=intersection[:,j]
        replace=(i>best_intersection)|((i==best_intersection)&(j<best_index))
        best_intersection[replace]=i[replace];best_index[replace]=j
        union=ga+pa[j]-i
        iou=np.divide(i,union,out=np.zeros(m),where=union>0)
        value=np.divide(iou*i,ga,out=np.zeros(m),where=ga>0)
        recall[replace]=value[replace]
        target=assignment[j];best_precision[target]=max(best_precision[target],raw[j])
        r[k]=recall.sum();s[k]=best_precision.sum()
    return ordered,r,s


def location_curve(truth,predictions,label,thresholds):
    thresholds=np.asarray(thresholds,float)
    if thresholds.ndim!=1 or not np.isfinite(thresholds).all() or ((thresholds<0)|(thresholds>1)).any():raise ValueError('Invalid thresholds')
    actual={x.sample_id:x for x in truth};guesses={x.sample_id:x for x in predictions}
    if len(actual)!=len(truth) or len(guesses)!=len(predictions) or set(actual)!=set(guesses):raise ValueError('Prediction IDs must match unique validation IDs')
    output={}
    for cls,descending in [(label,True),('solar_panel',False)]:
        gt_count=0;pred_count=np.zeros(len(thresholds),int);sum_r=np.zeros(len(thresholds));sum_s=np.zeros(len(thresholds))
        for key,sample in actual.items():
            gt=[x for x in sample.instances if x.label==cls];pred=guesses[key].instances
            prob=np.array([x.confidence for x in pred],float)
            if not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any():raise ValueError('Invalid anomaly probabilities')
            order,r,s=_prefixes(gt,pred,prob,descending)
            count=np.searchsorted(-prob[order],-thresholds,side='right') if descending else np.searchsorted(prob[order],thresholds,side='left')
            gt_count+=len(gt);pred_count+=count;sum_r+=r[count];sum_s+=s[count]
        recall=sum_r/gt_count if gt_count else np.zeros_like(sum_r)
        precision=np.divide(sum_s,pred_count,out=np.zeros_like(sum_s),where=pred_count>0)
        f1=np.divide(2*recall*precision,recall+precision,out=np.zeros_like(sum_r),where=recall+precision>0)
        output['anomaly' if descending else 'normal']=dict(gt=gt_count,pred=pred_count,recall=recall,precision=precision,f1=f1)
    return output
