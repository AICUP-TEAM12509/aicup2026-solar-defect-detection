"""Approximate layout correspondences; never assumes EO/IR pixel alignment."""
import numpy as np


def relative_positions(polygons):
    if not polygons:return np.empty((0,2))
    bounds=np.array([p.bounds for p in polygons]);low=bounds[:,:2].min(0);high=bounds[:,2:].max(0)
    points=np.array([[p.centroid.x,p.centroid.y] for p in polygons])
    return (points-low)/np.maximum(high-low,1e-9)


def layout_matches(eo,ir,max_distance=.05):
    a=relative_positions(eo);b=relative_positions(ir)
    if not len(a) or not len(b):return []
    distance=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    ab=distance.argmin(1);ba=distance.argmin(0)
    return [(i,int(j),float(distance[i,j])) for i,j in enumerate(ab) if ba[j]==i and distance[i,j]<=max_distance]


def noisy_or_prior(target,prior,alpha):
    if not 0<=alpha<=1:raise ValueError('Prior alpha must be in [0,1]')
    target=np.asarray(target,dtype=np.float64);prior=np.asarray(prior,dtype=np.float64)
    return target+(1-target)*alpha*prior  # preserve tiny probabilities and alpha=0 exactly
