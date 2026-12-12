"""Shared coordinate/preprocessing contract for the external PV-HSD audit."""
import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import Point,Polygon


def normalise_ir_frame(rgb):
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or min(rgb.shape[:2])<=0:raise ValueError('Expected nonempty uint8 RGB')
    h,w=rgb.shape[:2]
    if (h,w)==(512,640):return rgb
    if abs(w/h-1.25)>.02:return None
    return cv2.resize(rgb,(640,512),interpolation=cv2.INTER_AREA)


def yolo_records(lines,width,height):
    result=[]
    if width<=0 or height<=0:raise ValueError('Invalid image dimensions')
    for index,line in enumerate(lines,1):
        if not line.strip():continue
        values=line.split()
        if len(values)!=5:raise ValueError(f'YOLO row{index}: expected5 fields')
        cls,x,y,w,h=map(float,values)
        if not np.isfinite([cls,x,y,w,h]).all() or cls!=0 or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
            raise ValueError(f'YOLO row{index}: invalid PV-HSD class/normalized box')
        result.append(dict(line=line.strip(),center=(x*width,y*height),box=((x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height)))
    return result


def filter_modules(polygons):
    good=[p for p in polygons if p.is_valid and p.area>0]
    if not good:return []
    median=float(np.median([p.area for p in good]))
    return [p for p in good if .3*median<=p.area<=3*median and p.area/p.minimum_rotated_rectangle.area>.85]


def predict_modules(rgb,net):
    from . import module_split as ms
    work=ms.working_image(rgb,'IR')
    return filter_modules([Polygon(q) for q,_ in ms.split_modules(work,ms.predict_interior(net,work),'IR')])


def modules_mask(shape,polygons):
    mask=np.zeros(shape,np.uint8)
    for p in polygons:cv2.fillPoly(mask,[np.round(np.asarray(p.exterior.coords)).astype(np.int32)],1)
    return mask


def module_labels(polygons,centers):
    inner=[affinity.scale(p,.9,.9) for p in polygons]
    return np.array([any(p.contains(Point(*xy)) for xy in centers) for p in inner],bool)


def winning_boundaries(polygons,boxes,confidence):
    from .detector_fusion import associate_boxes
    maximum,_,matches=associate_boxes(polygons,boxes,confidence)
    boxes=np.asarray(boxes,float).reshape(-1,4);confidence=np.asarray(confidence,float)
    distance=np.full(len(polygons),np.nan);relative=distance.copy()
    for j,(poly,own) in enumerate(zip(polygons,matches)):
        if not own:continue
        index=own[int(np.argmax(confidence[own]))];center=Point(*((boxes[index,:2]+boxes[index,2:])/2))
        if not poly.contains(center):raise ValueError('Inner90-associated center outside original module')
        corners=np.asarray(poly.minimum_rotated_rectangle.exterior.coords[:-1]);short=np.linalg.norm(corners-np.roll(corners,1,axis=0),axis=1).min()
        distance[j]=poly.boundary.distance(center);relative[j]=distance[j]/short
    return maximum,distance,relative
