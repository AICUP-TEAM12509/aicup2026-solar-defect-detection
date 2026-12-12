"""Geometry/classification recall separation for the EO crack pipeline."""
import numpy as np
import shapely
from .official_scoring import class_image
from .causes import cause


def probability(instance):
    if instance.confidence is None or not np.isfinite(instance.confidence) or not 0<=instance.confidence<=1:
        raise ValueError('Missing/nonfinite classifier confidence; cannot reconstruct raw probability')
    if instance.label=='crack':return float(instance.confidence)
    if instance.label=='solar_panel':return float(1-instance.confidence)
    raise ValueError('Unexpected EO class in prediction cache')


def short_side(polygon):
    rectangle=polygon.minimum_rotated_rectangle
    if rectangle.is_empty or rectangle.geom_type!='Polygon':return 0.
    coordinates=np.asarray(rectangle.exterior.coords)
    return float(np.linalg.norm(np.diff(coordinates,axis=0),axis=1).min())


def diagnostic_rows(truth,predicted,threshold,fold):
    """Every GT crack gets class-agnostic coverage, hard hit and official r(g)."""
    objects=[i for i in truth.instances if i.label=='crack'];polygons=[i.polygon for i in predicted.instances]
    if not objects:return []
    gt=[i.polygon for i in objects];ga=np.array([p.area for p in gt]);pa=np.array([p.area for p in polygons])
    intersections=shapely.area(shapely.intersection(np.array(gt,dtype=object)[:,None],np.array(polygons,dtype=object)[None,:])) if polygons else np.zeros((len(gt),0))
    unions=ga[:,None]+pa[None,:]-intersections;iou=np.divide(intersections,unions,out=np.zeros_like(intersections),where=unions>0)
    probabilities=np.array([probability(i) for i in predicted.instances]);positive=probabilities>=threshold
    current=[i for i,h in zip(predicted.instances,positive) if h]
    soft=class_image(objects,current)['recall'];rows=[]
    for index,obj in enumerate(objects):
        covered=iou[index]>=.5
        rows.append(dict(fold=fold,group=truth.group_id,short_side=short_side(obj.polygon),cause=cause('crack',obj.text or ''),
            geometry_covered=bool(covered.any()),pipeline_hit=bool((covered&positive).any()),soft_recall=float(soft[index]),
            best_geometry_iou=float(iou[index].max()) if polygons else 0.,max_covered_probability=float(probabilities[covered].max()) if covered.any() else None))
    return rows


def summarize(rows):
    n=len(rows);covered=sum(r['geometry_covered'] for r in rows);hit=sum(r['pipeline_hit'] for r in rows)
    return dict(gt=n,geometry_covered=covered,segmentation_missed=n-covered,geometry_coverage=covered/n if n else None,pipeline_hits=hit,hard_recall=hit/n if n else None,
                soft_recall=float(np.mean([r['soft_recall'] for r in rows])) if n else None,conditional_classifier_recall=hit/covered if covered else None)


def branch(rows,clear_gap=.10):
    if not rows:raise ValueError('No GT cracks to diagnose')
    median=float(np.median([r['short_side'] for r in rows]));small=summarize([r for r in rows if r['short_side']<median]);large=summarize([r for r in rows if r['short_side']>=median]);all_=summarize(rows)
    gap=large['hard_recall']-small['hard_recall'] if small['gt'] and large['gt'] else None
    selected='segmentation' if all_['segmentation_missed']/all_['gt']>.30 else 'high_resolution' if gap is not None and gap>=clear_gap else 'stop_and_report'
    return dict(selected=selected,median_crack_short_side=median,large_minus_small_recall=gap,clear_gap=clear_gap,all=all_,small=small,large=large)
