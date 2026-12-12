"""Native-grid probability masks; anchor-box instance matching across views.

Missing views vote zero. An instance receives at most one vote from each view;
unmatched detections start new anchors. No class semantic map collapses objects.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import math
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.affinity import translate
from .geometry import mask_to_polygons, clip_polygon, simplify_polygon
from .schema import Instance
from .provenance import artifacts,config_sha,check_artifacts


def member_settings(config,spec):
    override=spec.get('config',{}) if isinstance(spec,dict) else {}
    result=config|override
    result['prediction']=config['prediction']|override.get('prediction',{})
    if override.get('tta',config.get('tta',['identity']))!=config.get('tta',['identity']):
        raise ValueError('All members must use the declared global TTA views')
    return result


def ensemble_source(config,models):
    models=[models] if isinstance(models,(str,Path)) else list(models)
    if not models:raise ValueError('No ensemble members')
    members=[];unique={}
    for spec in models:
        weight=spec['weights'] if isinstance(spec,dict) else spec
        record=artifacts([weight])[0];unique[record['path']]=record
        members.append(dict(**record,config_sha256=config_sha(member_settings(config,spec))))
    return dict(artifacts=list(unique.values()),members=members,tta=config.get('tta',['identity']),
                config_sha256=config_sha(config))


@dataclass
class ProbabilityInstance:
    probability: np.ndarray
    confidence: float
    label: str
    bbox: tuple
    origin: tuple = (0, 0)  # x,y of stored crop
    image_shape: tuple | None = None

    def __post_init__(self):
        self.probability=np.asarray(self.probability,dtype=np.float32)
        if self.image_shape is None: self.image_shape=self.probability.shape
        self.image_shape=tuple(self.image_shape)
        self.origin=tuple(self.origin)
        x,y=self.origin
        if (self.probability.ndim!=2 or len(self.image_shape)!=2 or len(self.origin)!=2 or
            any(not isinstance(v,(int,np.integer)) for v in (*self.origin,*self.image_shape)) or
            min(self.image_shape)<=0 or min(x,y)<0 or x+self.probability.shape[1]>self.image_shape[1] or
            y+self.probability.shape[0]>self.image_shape[0]):
            raise ValueError('Invalid ROI/native geometry')

    def dense(self):
        """Debug/compatibility helper. Production fusion/cache never calls it."""
        p=np.zeros(self.image_shape,np.float32);x,y=self.origin
        p[y:y+self.probability.shape[0],x:x+self.probability.shape[1]]=self.probability
        return p


def roi_bounds(bbox, shape, border=2):
    h,w=shape;x0,y0,x1,y1=bbox
    return max(0,math.floor(x0)-border),max(0,math.floor(y0)-border),min(w,math.ceil(x1)+border),min(h,math.ceil(y1)+border)


def compact(detection, border=2):
    """Losslessly remove zero margins, including legacy fused masks whose support
    extends outside the original anchor bbox. Never discard nonzero support."""
    p=detection.probability
    ys=np.flatnonzero(np.any(p!=0,axis=1));xs=np.flatnonzero(np.any(p!=0,axis=0))
    if not len(xs): return replace(detection,probability=np.zeros((0,0),np.float32),origin=(0,0))
    x0,x1=max(0,int(xs[0])-border),min(p.shape[1],int(xs[-1])+1+border)
    y0,y1=max(0,int(ys[0])-border),min(p.shape[0],int(ys[-1])+1+border)
    return replace(detection,probability=p[y0:y1,x0:x1].copy(),origin=(detection.origin[0]+x0,detection.origin[1]+y0))


def add_rois(first,second):
    if not first.probability.size: return second.origin,second.probability.copy()
    if not second.probability.size: return first.origin,first.probability.copy()
    ax,ay=first.origin;bx,by=second.origin
    x0,y0=min(ax,bx),min(ay,by)
    x1=max(ax+first.probability.shape[1],bx+second.probability.shape[1])
    y1=max(ay+first.probability.shape[0],by+second.probability.shape[0])
    total=np.zeros((y1-y0,x1-x0),np.float32)
    total[ay-y0:ay-y0+first.probability.shape[0],ax-x0:ax-x0+first.probability.shape[1]]=first.probability
    total[by-y0:by-y0+second.probability.shape[0],bx-x0:bx-x0+second.probability.shape[1]]+=second.probability
    return (x0,y0),total


def undo_flip(instance, view):
    p = instance.probability
    h, w = instance.image_shape
    ox,oy=instance.origin
    x0, y0, x1, y1 = instance.bbox
    if "h" in view:
        p = p[:, ::-1]
        x0, x1 = w-x1, w-x0
        ox=w-ox-p.shape[1]
    if "v" in view:
        p = p[::-1]
        y0, y1 = h-y1, h-y0
        oy=h-oy-p.shape[0]
    return replace(instance, probability=p.copy(), bbox=(x0, y0, x1, y1),origin=(ox,oy))


def fuse_views(views, *, match_iou=.5):
    if not views or not 0 <= match_iou <= 1:
        raise ValueError("Require views and match_iou in [0,1]")
    anchors = []
    shape = None
    for view_index, detections in enumerate(views):
        used = set()
        for detection in sorted(detections, key=lambda d: -d.confidence):
            detection=compact(detection)
            p = np.asarray(detection.probability)
            if p.ndim != 2 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not math.isfinite(detection.confidence):
                raise ValueError("Expected finite probability masks in [0,1]")
            if shape is not None and detection.image_shape != shape:
                raise ValueError("View masks must share native shape")
            shape = detection.image_shape
            candidates = []
            for j, (anchor, total, confidence, born) in enumerate(anchors):
                if j in used or born == view_index or anchor.label != detection.label:
                    continue
                a, b = box(*anchor.bbox), box(*detection.bbox)
                union = a.union(b).area
                iou = a.intersection(b).area/union if union else 0
                if iou >= match_iou:
                    candidates.append((-iou, j))
            if candidates:
                j = min(candidates)[1]
                anchor, total, confidence, born = anchors[j]
                origin,combined=add_rois(total,detection)
                anchors[j] = (anchor,replace(total,origin=origin,probability=combined), confidence+detection.confidence, born)
                used.add(j)
            else:
                anchors.append((detection, replace(detection,probability=p.copy()), detection.confidence, view_index))
                used.add(len(anchors)-1)
    return [replace(total, bbox=a.bbox, probability=total.probability/len(views), confidence=c/len(views)) for a, total, c, _ in anchors]


def instantiate(samples, probabilities, *, conf=.25, mask_threshold=.5, min_area=1, simplify_tolerance=0):
    if (not np.isfinite([conf, mask_threshold, min_area, simplify_tolerance]).all()
            or not 0 <= conf <= 1 or not 0 < mask_threshold < 1 or min(min_area, simplify_tolerance) < 0):
        raise ValueError("Invalid postprocessing parameters")
    if len(samples) != len(probabilities):
        raise ValueError("Sample/probability count mismatch")
    result = []
    for sample, detections in zip(samples, probabilities):
        instances = []
        for detection in detections:
            if detection.image_shape != sample.size:
                raise ValueError(f"{sample.sample_id}: probability/native size mismatch")
            if detection.confidence < conf:
                continue
            polygon = unary_union(mask_to_polygons(detection.probability > mask_threshold))
            polygon = translate(polygon,*detection.origin)
            polygon = clip_polygon(simplify_polygon(polygon, simplify_tolerance), sample.size[1], sample.size[0])
            if not polygon.is_empty and polygon.area >= min_area:
                instances.append(Instance(polygon, detection.label, confidence=detection.confidence))
        result.append(replace(sample, instances=instances))
    return result


def predict_probabilities(samples, config, models, repo=None, resolver=None, *, return_source=False):
    from ultralytics import YOLO
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.engine.results import Results
    from ultralytics.utils import ops
    import torch
    import torch.nn.functional as F
    from .segmentation import input_image, _record
    from .probability_predictor import ProbabilityPredictor
    models = [models] if isinstance(models, (str, Path)) else models
    views = config.get("tta", ["identity"])
    if not views or any(v not in ("identity", "h", "v", "hv") for v in views) or len(set(views)) != len(views):
        raise ValueError("tta must be unique identity/h/v/hv views")
    all_views = [[] for _ in samples]
    try:
        provenance=ensemble_source(config,models)
        for spec in models:
            settings = member_settings(config,spec)
            weight = spec if not isinstance(spec, dict) else spec["weights"]
            model = YOLO(str(weight))
            for index, sample in enumerate(samples):
                image, _ = input_image(sample, settings, resolver)
                for view in views:
                    source = image
                    if "h" in view: source = source[:, ::-1]
                    if "v" in view: source = source[::-1]
                    if source.shape[2] == 3: source = source[..., ::-1]
                    options = {k: v for k, v in settings["prediction"].items()
                               if k not in ("mask_threshold", "min_area", "simplify_tolerance")}
                    from .native_preprocess import predictor_factory
                    if settings.get('topology_policy')=='native_masks':options['rect']=False
                    result = model.predict(source.copy(), predictor=predictor_factory(ProbabilityPredictor,settings), verbose=False,
                                           retina_masks=True, **options)[0]
                    detections = result.roi_probabilities
                    all_views[index].append([undo_flip(d, view) for d in detections])
        result = [fuse_views(v, match_iou=config.get("ensemble_match_iou", .5)) for v in all_views]
        check_artifacts(provenance['artifacts'])
        if repo is not None:
            _record(config, repo, "predict_seg_probabilities", dict(status="success", models=[str(s) for s in models], views=views))
        return (result,provenance) if return_source else result
    except Exception as exc:
        if repo is not None: _record(config, repo, "predict_seg_probabilities", dict(status="failed", error=repr(exc)))
        raise


def save_cache(path, samples, probabilities):
    import json
    payload, rows = {}, []
    for i, (sample, detections) in enumerate(zip(samples, probabilities,strict=True)):
        detections=[compact(d) for d in detections]
        rows.append(dict(sample_id=sample.sample_id,detections=[dict(confidence=d.confidence,label=d.label,bbox=d.bbox,
            origin=d.origin,image_shape=d.image_shape) for d in detections]))
        for j,d in enumerate(detections): payload[f'm{i}_{j}']=d.probability
    payload["metadata"] = np.frombuffer(json.dumps(dict(format=2,samples=rows)).encode(), dtype=np.uint8)
    np.savez_compressed(path, **payload)


def load_cache(path, samples):
    import json
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes())
        legacy=isinstance(metadata,list)
        if not legacy and metadata.get('format')!=2: raise ValueError('Unknown probability cache format')
        rows = metadata if legacy else metadata['samples']
        if [r["sample_id"] for r in rows] != [s.sample_id for s in samples]:
            raise ValueError("Probability cache sample ID mismatch")
        result=[]
        for i,row in enumerate(rows):
            detections=[]
            if legacy:
                for p,d in zip(archive[f'm{i}'],row['detections'],strict=True):
                    detections.append(compact(ProbabilityInstance(p,d['confidence'],d['label'],tuple(d['bbox']))))
            else:
                for j,d in enumerate(row['detections']):
                    if tuple(d['image_shape'])!=samples[i].size: raise ValueError('Cache native size mismatch')
                    detections.append(ProbabilityInstance(archive[f'm{i}_{j}'].copy(),d['confidence'],d['label'],
                        tuple(d['bbox']),tuple(d['origin']),tuple(d['image_shape'])))
            result.append(detections)
        return result
