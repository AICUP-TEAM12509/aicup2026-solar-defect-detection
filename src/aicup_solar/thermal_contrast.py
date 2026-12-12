"""Fixed local-tail contrast hypotheses, derived from mean and P95 only.

The brightness direction and global module mean need not identify a small cell
hotspot. P95 - mean measures within-module nonuniformity; robust ranking remains
within the same image and uses no labels or fitted coefficients.
"""
import numpy as np


def contrast_heat(features,include_mean=False):
    features=np.asarray(features,float)
    if features.ndim!=2 or features.shape[1]!=3 or not np.isfinite(features).all():raise ValueError('Expected finite N x 3 features')
    result=np.zeros(len(features));visible=features[:,0]>0
    if visible.sum()<2:return result
    contrast=features[:,1]-features[:,0];valid=contrast[visible]
    scale=max(1.,1.4826*float(np.median(abs(valid-np.median(valid)))))
    z=(contrast-np.median(valid))/scale
    if include_mean:
        means=features[visible,0];scale=max(1.,1.4826*float(np.median(abs(means-np.median(means)))))
        z=np.maximum(z,(features[:,0]-np.median(means))/scale)
    result[visible]=np.clip(z[visible],0,20)
    return result
