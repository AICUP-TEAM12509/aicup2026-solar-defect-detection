"""Training-only context decoupling and label-free same-image references."""
import cv2
import numpy as np
from functools import lru_cache


def interior_alpha(shape,margin=.25,feather=.03):
    return _interior_alpha(int(shape[0]),int(shape[1]),float(margin),float(feather))


@lru_cache(maxsize=32)
def _interior_alpha(h,w,margin,feather):
    # Match module_cls.warp's destination corners exactly, including its w/h
    # convention; feather inward so donor context never enters the interior.
    mx=w*margin/(1+2*margin);my=h*margin/(1+2*margin)
    yy,xx=np.mgrid[:h,:w]
    distance=np.minimum.reduce([xx-mx,(w-1-mx)-xx,yy-my,(h-1-my)-yy])
    alpha=np.clip(distance/max(1.,min(h,w)*feather),0,1).astype(np.float32)[...,None]
    alpha.flags.writeable=False
    return alpha


def transplant(interior,background,margin=.25):
    if interior.shape!=background.shape:raise ValueError('Aligned crop shapes must match')
    alpha=interior_alpha(interior.shape,margin)
    return np.rint(alpha*interior+(1-alpha)*background).clip(0,255).astype(np.uint8)


def peer_medians(crops):
    """Exact leave-one-out medians via central order statistics, no labels."""
    x=np.asarray(crops);n=len(x)
    if n<2: return np.zeros_like(x)  # no peers available at inference
    k=n//2
    if n%2==0:
        middle=np.partition(x,[k-1,k],axis=0)[[k-1,k]]
        return np.where(x<=middle[0],middle[1],middle[0]).astype(np.uint8)
    a,b,c=np.partition(x,[k-1,k,k+1],axis=0)[[k-1,k,k+1]].astype(np.float32)
    values=np.where(x<=a,(b+c)/2,np.where(x>=c,(a+b)/2,(a+c)/2))
    return np.rint(values).astype(np.uint8)


def relative_view(crop,peer):
    value=np.clip(128+.5*(crop.astype(np.float32)-peer.astype(np.float32)),0,255)
    foreground=(crop.max(2)>10)|(peer.max(2)>10)
    return (np.rint(value).astype(np.uint8)*foreground[...,None])


def strong_appearance(crop,rng,modality):
    foreground=crop.max(2)>10;value=crop.astype(np.float32)/255
    if modality=='IR':
        knots=np.r_[0,np.cumsum(rng.uniform(.1,2,4))];knots/=knots[-1]
        value=np.interp(value,np.linspace(0,1,5),knots).astype(np.float32)
    value=np.clip((value-value.mean())*rng.uniform(.5,1.8)+value.mean(),0,1)
    value=np.clip(value*rng.uniform(.5,1.6)+rng.uniform(-.15,.15),0,1)
    if rng.random()<.7:
        h,w=value.shape[:2];scale=rng.uniform(.3,1.)
        value=cv2.resize(cv2.resize(value,(max(4,int(w*scale)),max(4,int(h*scale))),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_LINEAR)
    if rng.random()<.5:value=cv2.GaussianBlur(value,(5,5),float(rng.uniform(.5,2)))
    crop=np.rint(value*255).astype(np.uint8)
    if rng.random()<.7:
        ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(crop,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(20,96))])
        if not ok:raise ValueError('JPEG augmentation failed')
        crop=cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    crop[~foreground]=0
    return crop
