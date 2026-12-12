"""Fixed-square native-mask inference uses the identical training letterbox."""
from functools import partial
import numpy as np
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from .mask_geometry import letterbox


class NativeInputMixin:
    def __init__(self,*args,native_fill=None,**kwargs):
        self.native_fill=native_fill
        super().__init__(*args,**kwargs)

    def pre_transform(self,images):
        if self.native_fill is None:return super().pre_transform(images)
        if self.imgsz[0]!=self.imgsz[1]:raise ValueError('Native masks require square network input')
        output=[]
        for image in images:
            fill=np.full(image.shape[2],self.native_fill) if np.isscalar(self.native_fill) else np.asarray(self.native_fill)
            if len(fill)!=image.shape[2]:raise ValueError('native_fill channel mismatch')
            if len(fill)==3:fill=fill[::-1] # config RGB; source BGR
            output.append(letterbox(image,np.zeros((0,*image.shape[:2]),np.uint8),self.imgsz[0],fill)[0])
        return output


class NativeSegmentationPredictor(NativeInputMixin,SegmentationPredictor):pass


def predictor_factory(cls,config):
    return partial(cls,native_fill=config.get('native_fill',114)) if config.get('topology_policy')=='native_masks' else cls
