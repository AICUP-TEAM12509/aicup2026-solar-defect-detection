"""WP14 relative IR inputs. Private pixels/caches stay outside the repository."""
import cv2
import numpy as np
import torch
from torch import nn
from . import ir_blob, module_cls as mc

PALETTES=('INFERNO','MAGMA','HOT','JET','GRAY')


def recolour(rgb,palette,quality):
    """Whole-image palette then JPEG; black is applied before encoding, not after."""
    if palette not in PALETTES:raise ValueError('Unknown palette')
    if not 60<=quality<=95:raise ValueError('JPEG quality outside registered range')
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    colour=np.repeat(gray[...,None],3,2) if palette=='GRAY' else cv2.cvtColor(cv2.applyColorMap(gray,getattr(cv2,'COLORMAP_'+palette)),cv2.COLOR_BGR2RGB)
    colour[rgb.max(2)<=10]=0
    ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(colour,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,int(quality)])
    if not ok:raise OSError('JPEG encoding failed')
    return cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)


def canonical_maps(rgb,polygons):
    """Return N×32×48×2 bounded relative channels and original blob z.

    Channel0: repeat-suppressed top-hat / image scalar MAD, divided by 8.
    Channel1: canonical brightness minus symmetric peer median / peer MAD / 8.
    Median/MAD include every module, without labels or excluding hot modules.
    No dataset-fitted fallback: single/small images use the fixed noise floor.
    """
    n=len(polygons);w,h=ir_blob.GRID
    if not n:return np.zeros((0,h,w,2),np.float32),np.zeros(0,np.float32)
    lum=ir_blob.thermal_intensity(rgb)
    crops=np.stack([ir_blob._canonical(lum,mc.module_quad(p))[0] for p in polygons])
    hats=np.empty_like(crops);k=ir_blob.BACKGROUND_KERNEL;pad=k//2
    for i,crop in enumerate(crops):
        image=np.clip(crop,0,255).astype(np.uint8)
        bg=cv2.medianBlur(cv2.copyMakeBorder(image,pad,pad,pad,pad,cv2.BORDER_REFLECT),k)[pad:-pad,pad:-pad]
        hats[i]=cv2.GaussianBlur(crop-bg.astype(np.float32),(3,3),0)
    if n>=ir_blob.MIN_REPEAT_MODULES:
        repeat=np.percentile(np.concatenate([hats,hats[:,::-1,::-1]]),ir_blob.REPEAT_QUANTILE,axis=0)
        hats=np.clip(hats-repeat,0,None)
    inner=np.zeros((h,w),bool);b=ir_blob.BORDER;inner[b:-b,b:-b]=True
    peaks=np.where(inner,hats,0).reshape(n,-1).max(1)
    centre=float(np.median(peaks));scale=max(ir_blob.NOISE_FLOOR,1.4826*float(np.median(abs(peaks-centre))))
    z=((peaks-centre)/scale).astype(np.float32)
    # z for comparison must exactly reproduce the frozen original small-image fallback.
    if n<ir_blob.MIN_REPEAT_MODULES:z=((peaks-ir_blob.FALLBACK_CENTRE)/max(ir_blob.FALLBACK_SCALE,ir_blob.NOISE_FLOOR)).astype(np.float32)
    stack=np.concatenate([crops,crops[:,::-1,::-1]])
    median=np.median(stack,axis=0);mad=np.maximum(ir_blob.NOISE_FLOOR,1.4826*np.median(abs(stack-median),axis=0))
    maps=np.stack([np.clip(hats/scale/8,0,4),np.clip((crops-median)/mad/8,-4,4)],axis=-1).astype(np.float32)
    return maps,z


def embed_maps(maps,size=mc.CROP,margin=mc.MARGIN):
    """Map canonical pixel centres onto the same inner rectangle as mc.warp."""
    h,w=size;ch,cw=maps.shape[:2]
    mx=w*margin/(1+2*margin);my=h*margin/(1+2*margin)
    source=np.array([[0,0],[cw-1,0],[cw-1,ch-1],[0,ch-1]],np.float32)
    target=np.array([[mx,my],[w-1-mx,my],[w-1-mx,h-1-my],[mx,h-1-my]],np.float32)
    return cv2.warpPerspective(maps,cv2.getPerspectiveTransform(source,target),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def make_input(crop,maps,*,relative=True):
    rgb=np.asarray(crop,np.float32)/255
    if relative:rgb=np.concatenate([rgb,embed_maps(maps,crop.shape[:2])],axis=-1)
    return np.ascontiguousarray(rgb.transpose(2,0,1))


def augment_input(crop,maps,rng):
    """Shared geometric augmentation of RGB and relative fields.

    Palette/JPEG and physical relative fields have already been recomputed from
    the full image. Post-channel intensity/gamma changes are deliberately absent.
    """
    value=make_input(crop,maps).transpose(1,2,0)
    if rng.random()<.5:value=value[:,::-1]
    if rng.random()<.5:value=value[::-1]
    value=np.ascontiguousarray(value);h,w=value.shape[:2]
    if rng.random()<.8:
        src=np.array([[0,0],[w,0],[w,h],[0,h]],np.float32)
        dst=(src+rng.normal(0,.025,(4,2))*[w,h]).astype(np.float32)
        value=cv2.warpPerspective(value,cv2.getPerspectiveTransform(src,dst),(w,h),flags=cv2.INTER_LINEAR)
    return np.ascontiguousarray(value.transpose(2,0,1))


class RelativeIRNet(mc.ModuleNet):
    def __init__(self,pretrained=True):
        super().__init__(pretrained=pretrained,arch='resnet34')
        old=self.body.conv1
        new=nn.Conv2d(5,old.out_channels,old.kernel_size,old.stride,old.padding,bias=False)
        with torch.no_grad():new.weight.zero_();new.weight[:,:3].copy_(old.weight)
        self.body.conv1=new
        self.mean=torch.cat([self.mean,torch.zeros((1,2,1,1))],dim=1)
        self.std=torch.cat([self.std,torch.ones((1,2,1,1))],dim=1)


class SoftHotspot:
    """Exact localization sufficient statistics for repeated threshold queries.

    Equivalent to official_scoring.class_image, including largest-intersection
    recall choice and best-s duplicate suppression. Geometry is never adjusted.
    """
    def __init__(self,truth,polygons,slices):
        import shapely
        from shapely.ops import unary_union
        self.rows=[];self.size=sum(stop-start for _,start,stop in slices)
        for sid,start,stop in slices:
            g=[i.polygon for i in truth[sid].instances if i.label=='hotspot'];p=polygons[sid]
            if len(p)!=stop-start:raise ValueError('Geometry slice differs')
            ga=np.array([x.area for x in g]);pa=np.array([x.area for x in p])
            inter=shapely.area(shapely.intersection(np.array(g,dtype=object)[:,None],np.array(p,dtype=object)[None,:])) if g and p else np.zeros((len(g),len(p)))
            union=ga[:,None]+pa[None,:]-inter;iou=np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
            recall=iou*np.divide(inter,ga[:,None],out=np.zeros_like(inter),where=ga[:,None]>0)
            assignment=inter.argmax(0) if g else np.zeros(len(p),int)
            precision=np.zeros(len(p))
            if g and p:
                covered=unary_union(g)
                for j,poly in enumerate(p):
                    i=assignment[j]
                    if pa[j]>0 and inter[i,j]>0:precision[j]=iou[i,j]*(1-poly.intersection(covered).difference(g[i]).area/pa[j])
            self.rows.append(dict(sid=sid,start=start,stop=stop,ng=len(g),inter=inter,recall=recall,precision=precision,assignment=assignment))

    def score(self,hit,ids=None):
        hit=np.asarray(hit,bool)
        if hit.shape!=(self.size,):raise ValueError('Probability/geometry count differs')
        gt=pred=0;r=s=0.
        for row in self.rows:
            if ids is not None and row['sid'] not in ids:continue
            selected=np.flatnonzero(hit[row['start']:row['stop']]);gt+=row['ng'];pred+=len(selected)
            if not len(selected) or not row['ng']:continue
            winners=selected[row['inter'][:,selected].argmax(1)]
            r+=float(row['recall'][np.arange(row['ng']),winners].sum())
            # Each GT only retains the highest s among selected predictions.
            v=np.zeros(row['ng']);np.maximum.at(v,row['assignment'][selected],row['precision'][selected]);s+=float(v.sum())
        precision=s/pred if pred else 0.;recall=r/gt if gt else 0.
        return dict(gt=gt,pred=pred,r=r,s=s,precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0.)


def select_threshold(calibrator,probabilities,z,ids,thresholds,merge=False):
    """Only explicitly supplied inner-validation IDs contribute to selection."""
    table=[]
    for t in thresholds:
        scores=[]
        for mode,p in probabilities.items():
            hit=np.asarray(p)>=t
            if merge:hit|=np.asarray(z[mode])>=8
            scores.append(calibrator.score(hit,ids)['f1'])
        table.append(dict(threshold=t,mean_f1=float(np.mean(scores))))
    best=max(table,key=lambda row:(row['mean_f1'],row['threshold']))
    return best['threshold'],table
