"""Soft native masks, pinned to Ultralytics 8.4.214 post-NMS segment layout."""
import math
import torch
import torch.nn.functional as F
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops
from .native_preprocess import NativeInputMixin


def native_probabilities(proto, coefficients, boxes, shape):
    """Same interpolation and padding lattice as process_mask_native; sigmoid
    replaces gt(0). Strict >.5 is the corresponding binary decision.
    """
    c,mh,mw=proto.shape
    if coefficients.ndim!=2 or coefficients.shape[1]!=c or len(boxes)!=len(coefficients):
        raise ValueError('Mask coefficients/prototypes/boxes mismatch')
    if not len(coefficients): return proto.new_zeros((0,*shape))
    logits=(coefficients.float()@proto.float().reshape(c,-1)).reshape(1,-1,mh,mw)
    return probabilities_from_logits(logits,boxes,shape)


def probabilities_from_logits(logits,boxes,shape):
    mh,mw=logits.shape[-2:]
    gain=min(4*mh/shape[0],4*mw/shape[1])
    pad=(4*mh-max(round(shape[0]*gain),1)) | (4*mw-max(round(shape[1]*gain),1))
    factor=4//math.gcd(4,pad | pad//2)
    if factor>1: logits=F.interpolate(logits,scale_factor=factor,mode='bilinear')
    logits=ops.scale_masks(logits,shape)[0]
    probabilities=logits.sigmoid()
    # Float32 sigmoid can round tiny positive logits to exactly .5. Preserve
    # the strict zero-logit classification boundary without changing other bins.
    half=probabilities.new_tensor(.5)
    probabilities=torch.where((logits>0)&(probabilities==half),torch.nextafter(half,half+1),probabilities)
    return ops.crop_mask(probabilities,boxes)


class ProbabilityPredictor(NativeInputMixin,SegmentationPredictor):
    def construct_result(self,pred,img,orig_img,img_path,proto):
        # construct_result receives post-NMS Nx(6+nm), not raw head tensors.
        if pred.ndim!=2 or pred.shape[1]!=6+proto.shape[0]:
            raise ValueError('Expected post-NMS xyxy/conf/class/mask-coeff layout')
        shape=orig_img.shape[:2]
        pred[:,:4]=ops.scale_boxes(img.shape[2:],pred[:,:4],shape)
        from .seg_ensemble import ProbabilityInstance,roi_bounds
        crops=[]
        c,mh,mw=proto.shape
        planes=(pred[:,6:].float()@proto.float().reshape(c,-1)).reshape(-1,mh,mw)
        # One full native plane at a time, never NxHxW on GPU. Only ROI crosses
        # to CPU and survives this loop. Native interpolation stays bit-identical.
        for row,logits in zip(pred,planes):
            bbox=tuple(row[:4].tolist())
            x0,y0,x1,y1=roi_bounds(bbox,shape)
            plane=probabilities_from_logits(logits[None,None],row[None,:4],shape)[0]
            crop=plane[y0:y1,x0:x1].contiguous().cpu().numpy().copy()
            crops.append(ProbabilityInstance(crop,float(row[4]),self.model.names[int(row[5])],bbox,(x0,y0),shape))
            del plane
        result=Results(orig_img,path=img_path,names=self.model.names,boxes=pred[:,:6])
        result.roi_probabilities=crops
        return result
