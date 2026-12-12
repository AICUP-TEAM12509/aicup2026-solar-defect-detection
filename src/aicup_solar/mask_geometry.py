"""Joint image/per-instance raster geometry, with explicit interpolation/fill."""
import cv2
import numpy as np


def letterbox(image,masks,side,fill):
    h,w=image.shape[:2];gain=min(side/h,side/w)
    nh,nw=round(h*gain),round(w*gain);top,left=(side-nh)//2,(side-nw)//2
    canvas=np.empty((side,side,image.shape[2]),np.uint8);canvas[:]=fill
    canvas[top:top+nh,left:left+nw]=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
    targets=np.zeros((len(masks),side,side),np.uint8)
    for i,mask in enumerate(masks):
        targets[i,top:top+nh,left:left+nw]=cv2.resize(mask.astype(np.uint8),(nw,nh),interpolation=cv2.INTER_NEAREST)
    return canvas,targets,((gain,gain),(left,top))


def affine(image,masks,*,scale=0,translation=0,degrees=0,fill=114,rng=None):
    rng=np.random if rng is None else rng
    if not np.isfinite([scale,translation,degrees]).all() or not 0<=scale<1 or not 0<=translation<=1 or not 0<=degrees<=180:
        raise ValueError('Invalid native affine ranges')
    h,w=image.shape[:2]
    matrix=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),rng.uniform(-degrees,degrees),rng.uniform(1-scale,1+scale))
    matrix[:,2]+=[rng.uniform(-translation,translation)*w,rng.uniform(-translation,translation)*h]
    color=tuple(float(x) for x in fill) if not np.isscalar(fill) else tuple([float(fill)]*image.shape[2])
    warped=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=color)
    targets=np.zeros((len(masks),h,w),np.uint8)
    for i,mask in enumerate(masks):
        targets[i]=cv2.warpAffine(mask.astype(np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return warped,targets,matrix


def mosaic(items,side,fill,*,rng=None):
    """Four letterboxed tiles on 2S canvas, then random S crop. No blending,
    each original instance keeps its own mask; clipped remnants filtered later."""
    if len(items)!=4:raise ValueError('Mosaic requires four samples')
    rng=np.random if rng is None else rng
    c=items[0][0].shape[2]
    canvas=np.empty((2*side,2*side,c),np.uint8);canvas[:]=fill
    masks,classes=[],[]
    for index,(image,source,labels) in enumerate(items):
        if image.shape[2]!=c:raise ValueError('Mosaic channels mismatch')
        tile,targets,_=letterbox(image,source,side,fill)
        x,y=(index%2)*side,(index//2)*side
        canvas[y:y+side,x:x+side]=tile
        for target,label in zip(targets,labels,strict=True):
            placed=np.zeros((2*side,2*side),np.uint8);placed[y:y+side,x:x+side]=target
            masks.append(placed);classes.append(label)
    x,y=map(int,rng.uniform(0,side+1,2))
    cropped=np.stack([m[y:y+side,x:x+side] for m in masks]) if masks else np.zeros((0,side,side),np.uint8)
    return canvas[y:y+side,x:x+side].copy(),cropped,np.asarray(classes,dtype=np.int64)


def retained_targets(masks,classes,min_area,side):
    keep,boxes=[],[]
    for index,mask in enumerate(masks):
        y,x=np.nonzero(mask)
        if len(x) and len(x)>=min_area:
            keep.append(index);x0,x1,y0,y1=x.min(),x.max()+1,y.min(),y.max()+1
            boxes.append([(x0+x1)/2/side,(y0+y1)/2/side,(x1-x0)/side,(y1-y0)/side])
    return masks[keep],classes[keep],np.asarray(boxes,dtype=np.float32).reshape(-1,4)
