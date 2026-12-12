"""Native per-instance masks: one identity retains every component and hole.

YOLO text hulls are discovery metadata only. Loss/validation targets come from
lossless NPZ masks. Resize/letterbox nearest sampling is explicit and separate
from the lossless native-grid export contract. Advanced augmentations fail closed.
"""
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils.patches import imread
from .mask_geometry import letterbox,affine,mosaic,retained_targets


class NativeMaskDataset(YOLODataset):
    def __init__(self, *args, **kwargs):
        self.hyp = kwargs["hyp"]
        super().__init__(*args, **kwargs)
        self.min_mask_area=float(self.data.get('native_mask_min_area',1))
        fill=self.data.get('native_fill',114)
        self.fill=np.full(self.data['channels'],fill) if np.isscalar(fill) else np.asarray(fill)
        if self.fill.shape!=(self.data['channels'],) or not np.isfinite(self.fill).all() or ((self.fill<0)|(self.fill>255)).any():
            raise ValueError('native_fill must match selected channels and lie in [0,255]')
        self.fill=self.fill.astype(np.uint8)
        if len(self.fill)==3:self.fill=self.fill[::-1] # RGB config -> BGR file loader
        if not np.isfinite(self.min_mask_area) or self.min_mask_area<0:raise ValueError('Invalid native_mask_min_area')
        if getattr(self.hyp,'classes',None) is not None or getattr(self.hyp,'single_cls',False):
            raise ValueError('native_masks does not support classes/single_cls remapping')
        if self.augment:
            unsupported = [key for key in ("mixup", "cutmix", "copy_paste", "shear", "perspective") if getattr(self.hyp, key, 0)]
            if unsupported:
                raise ValueError(f"Unsupported native mask augmentations: {unsupported}")

    def close_mosaic(self, hyp):
        """Ultralytics calls this for the final `close_mosaic` epochs with a COPY of
        the arguments. __getitem__ reads self.hyp, so the switch must be applied here
        or mosaic would silently stay on until the last epoch."""
        from copy import copy
        self.hyp = copy(self.hyp)
        self.hyp.mosaic = 0.0
        super().close_mosaic(hyp)

    def _read(self,index):
        path = Path(self.im_files[index])
        image = imread(path, cv2.IMREAD_UNCHANGED)
        with np.load(path.parents[2]/"masks"/path.parent.name/(path.stem+".npz"), allow_pickle=False) as archive:
            masks, classes = archive["masks"].copy(), archive["classes"].copy()
        h, w = image.shape[:2]
        if masks.shape != (len(classes), h, w):
            raise ValueError(f"Mask/image mismatch: {path}")
        return image,masks,classes

    def __getitem__(self,index):
        path=Path(self.im_files[index]);image,masks,classes=self._read(index)
        h,w=image.shape[:2];side=self.imgsz
        ratio_pad=None
        if self.augment and np.random.random()<self.hyp.mosaic:
            indices=[index]+np.random.choice(len(self.im_files),3,replace=True).tolist()
            image,masks,classes=mosaic([self._read(i) for i in indices],side,self.fill)
            h,w=side,side;ratio_pad=((1.,1.),(0,0))
        else:
            image,masks,ratio_pad=letterbox(image,masks,side,self.fill)
        if self.augment:
            image,masks,_=affine(image,masks,scale=self.hyp.scale,translation=self.hyp.translate,
                                  degrees=self.hyp.degrees,fill=self.fill)
            for axis, probability in ((1, self.hyp.flipud), (2, self.hyp.fliplr)):
                if np.random.random() < probability:
                    image = np.flip(image, axis=axis-1)
                    masks = np.flip(masks, axis=axis)
            if image.shape[2] == 3:
                from ultralytics.data.augment import RandomHSV
                image = RandomHSV(self.hyp.hsv_h, self.hyp.hsv_s, self.hyp.hsv_v)({"img": image.copy()})["img"]
        canvas=image
        targets,classes,boxes=retained_targets(masks,classes,self.min_mask_area if self.augment else 1,side)
        if canvas.shape[2] == 3:
            canvas = canvas[..., ::-1]  # file loader BGR -> network RGB
        return dict(img=torch.from_numpy(canvas.transpose(2, 0, 1).copy()),
            cls=torch.tensor(classes, dtype=torch.float32).reshape(-1, 1),
            bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            masks=torch.from_numpy(targets.copy()), batch_idx=torch.zeros(len(classes)),
            im_file=str(path), ori_shape=(h, w), resized_shape=(side, side),
            ratio_pad=ratio_pad)


class NativeMaskTrainer(SegmentationTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        if self.args.cache: raise ValueError('native_masks image/target cache is not implemented')
        if self.args.rect or self.args.multi_scale or self.args.bgr:
            raise ValueError('native_masks does not support rect/multi_scale/bgr; refusing silent overrides')
        return NativeMaskDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch or 1,
            augment=mode == "train", hyp=self.args, rect=False, cache=False, stride=32,
            data=self.data, task="segment", prefix=f"{mode}: ",fraction=self.args.fraction if mode=='train' else 1.)
