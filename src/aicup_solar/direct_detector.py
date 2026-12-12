"""Direct OBB geometry/evaluation/combination without module-split inference."""
from dataclasses import replace
import numpy as np
import shapely
from shapely.geometry import Polygon
from .schema import Instance


def minimum_obb(polygon):
    rectangle=polygon.minimum_rotated_rectangle
    if rectangle.is_empty or rectangle.geom_type!='Polygon' or rectangle.area<=0:raise ValueError('Degenerate GT rectangle')
    points=np.asarray(rectangle.exterior.coords[:-1],float)
    return points,float(polygon.intersection(rectangle).area/polygon.union(rectangle).area)


def normalized_corners(points,size,padding):
    h,w=size;values=(np.asarray(points,float)+padding)/[w+2*padding,h+2*padding]
    if not np.isfinite(values).all() or (values<0).any() or (values>1).any():raise ValueError('Padding insufficient or invalid OBB coordinates')
    return values


def ious(left,right):
    if not left or not right:return np.zeros((len(left),len(right)))
    a=np.array(left,dtype=object)[:,None];b=np.array(right,dtype=object)[None,:]
    inter=shapely.area(shapely.intersection(a,b));union=shapely.area(a)+shapely.area(b)-inter
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)


def average_precision(truth,predictions):
    """101-point AP50, confidence-sorted one-to-one polygon matching."""
    ng=sum(len(v) for v in truth.values());rows=[]
    for sid,items in predictions.items():
        matrix=ious([i.polygon for i in items],[i.polygon for i in truth.get(sid,[])])
        for j,item in enumerate(items):rows.append((float(item.confidence),sid,j,matrix[j]))
    used={};tp=[]
    for _,sid,j,values in sorted(rows,key=lambda r:(-r[0],r[1],r[2])):
        seen=used.setdefault(sid,set());candidates=[k for k,v in enumerate(values) if v>=.5 and k not in seen]
        match=max(candidates,key=lambda k:(values[k],-k)) if candidates else None
        tp.append(match is not None)
        if match is not None:seen.add(match)
    if not ng:return None
    hit=np.cumsum(tp);recall=hit/ng;precision=hit/np.arange(1,len(tp)+1)
    return float(np.mean([max(precision[recall>=r],default=0.) for r in np.linspace(0,1,101)]))


def overlap(left,right):
    both=nl=nr=0
    for sid in sorted(set(left)|set(right)):
        a=left.get(sid,[]);b=right.get(sid,[]);nl+=len(a);nr+=len(b);matrix=ious([i.polygon for i in a],[i.polygon for i in b]);used_a=set();used_b=set()
        candidates=sorted([(-float(matrix[i,j]),i,j) for i in range(len(a)) for j in range(len(b)) if matrix[i,j]>=.5])
        for _,i,j in candidates:
            if i not in used_a and j not in used_b:both+=1;used_a.add(i);used_b.add(j)
    union=nl+nr-both
    return dict(detector=nl,baseline=nr,both=both,detector_only=nl-both,baseline_only=nr-both,jaccard=both/union if union else None,
        detector_also_baseline=both/nl if nl else None,baseline_also_detector=both/nr if nr else None)


def merge_sample(base,detections,label,mode,reason):
    """A replaces anomaly objects, B promotes best-IoU existing module or appends.

    Mode A preserves every other class exactly. Mode B never adds a duplicate
    when several detections refer to the same existing module. Unmatched boxes
    retain their raw detector geometry. Existing anomaly calls are never capped.
    """
    if mode=='A':
        return replace(base,instances=[i for i in base.instances if i.label!=label]+[replace(i,label=label,text=reason(i.polygon)) for i in detections])
    if mode!='B':raise ValueError(mode)
    output=list(base.instances);geometry=[i.polygon for i in output];promoted=set();extra=[]
    for d in detections:
        values=ious([d.polygon],geometry)[0] if geometry else np.zeros(0)
        k=int(np.argmax(values)) if len(values) else None
        if k is not None and values[k]>=.5:
            if k in promoted:continue
            promoted.add(k)
            if output[k].label==label:continue
            if output[k].label!='solar_panel':continue
            output[k]=Instance(output[k].polygon,label,reason(output[k].polygon),d.confidence)
        else:extra.append(replace(d,label=label,text=reason(d.polygon)))
    return replace(base,instances=output+extra)
