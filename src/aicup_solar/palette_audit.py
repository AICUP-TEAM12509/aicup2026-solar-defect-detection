"""WP15 blind colour-curve statistics, derived from WP11 palette_manifold.

WP11 is kept unchanged. The MST/path/projection algorithm is copied here to
expose quantitative curve statistics; no image plotting or export is provided.
"""
import cv2
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree,dijkstra
from scipy.stats import spearmanr


def colour_frame(rgb):
    fg=rgb.max(2)>10
    return bool(fg.any() and ((rgb.max(2).astype(int)-rgb.min(2).astype(int))[fg]>10).mean()>.1)


def describe(values):
    finite=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    if not len(finite):return dict(n=0)
    q=np.percentile(finite,[0,5,25,50,75,95,100])
    return dict(n=len(finite),mean=float(finite.mean()),**dict(zip(['min','p05','p25','median','p75','p95','max'],map(float,q))))


def fit_curve(rgb,max_colors=384):
    """Fit the same bright-oriented MST diameter as WP11, without reading labels.

    Returned pixel arc map and curve descriptor are internal arrays, not images
    to export. Legacy coverage ignores discarded bins; full_coverage also
    accounts for them and is reported separately.
    """
    rgb=np.asarray(rgb,np.uint8);mask=rgb.max(2)>10
    empty=dict(available=False,reason='empty',coverage=0.,full_coverage=0.,projection_rmse=None,curve_luma_rho=None,pixel_luma_rho=None,geometry_good=False)
    if not mask.any():return None,empty,None
    pixels=rgb[mask];original,inverse_pixels,original_counts=np.unique(pixels,axis=0,return_inverse=True,return_counts=True)
    colors=original;counts=original_counts
    if len(colors)>max_colors:
        quant=(pixels//8).astype(np.int16);bins,inverse,counts=np.unique(quant,axis=0,return_inverse=True,return_counts=True)
        sums=np.stack([np.bincount(inverse,weights=pixels[:,j],minlength=len(bins)) for j in range(3)],1)
        colors=sums/counts[:,None]
        if len(colors)>max_colors:
            chosen=np.argsort(-counts,kind='stable')[:max_colors];colors=colors[chosen];counts=counts[chosen]
    colors=colors.astype(float)
    if len(colors)<3:return None,empty|dict(reason='too_few_colors'),None
    edges=cdist(colors,colors);edges[edges==0]=1e-9;np.fill_diagonal(edges,0)
    tree=minimum_spanning_tree(edges);tree=tree+tree.T
    first=int(np.argmax(dijkstra(tree,indices=0)));distance,parent=dijkstra(tree,indices=first,return_predecessors=True);last=int(np.argmax(distance))
    path=[last]
    while path[-1]!=first:path.append(int(parent[path[-1]]))
    path=np.array(path[::-1]);curve=colors[path];luminance=curve@np.array([.299,.587,.114]);gap=float(abs(luminance[-1]-luminance[0]))
    if luminance[-1]<luminance[0]:curve=curve[::-1]
    delta=np.diff(curve,axis=0);length=np.linalg.norm(delta,axis=1);arc=np.r_[0,np.cumsum(length)]
    denom=np.maximum(length**2,1e-12);output=np.empty(len(original));errors=np.empty(len(original))
    for start in range(0,len(original),4096):
        value=original[start:start+4096].astype(float);v=value[:,None,:]-curve[None,:-1,:]
        t=np.clip((v*delta[None]).sum(2)/denom,0,1);residual=np.square(v-t[...,None]*delta[None]).sum(2)
        best=residual.argmin(1);row=np.arange(len(value));output[start:start+len(value)]=arc[best]+t[row,best]*length[best];errors[start:start+len(value)]=residual[row,best]
    positions=output[inverse_pixels]/max(float(arc[-1]),1e-9)
    sampled=np.stack([np.interp(np.linspace(0,arc[-1],128),arc,curve[:,j]) for j in range(3)],1)
    rho=float(spearmanr(np.arange(128),sampled@np.array([.299,.587,.114])).statistic)
    pixel_rho=float(spearmanr(pixels@np.array([.299,.587,.114]),positions).statistic)
    coverage=float(counts[path].sum()/counts.sum());full=float(counts[path].sum()/original_counts.sum());rmse=float(np.sqrt(np.average(errors,weights=original_counts)))
    metadata=dict(available=True,coverage=coverage,full_coverage=full,retained_mass=float(counts.sum()/original_counts.sum()),projection_rmse=rmse,endpoint_luminance_gap=gap,
        curve_luma_rho=rho if np.isfinite(rho) else None,pixel_luma_rho=pixel_rho if np.isfinite(pixel_rho) else None,
        geometry_good=bool(full>=.90 and rmse<=8),legacy_oriented=bool(gap>=5 and coverage>=.90 and rmse<=8),colors=len(colors),path_colors=len(path))
    field=np.zeros(mask.shape,np.float32);field[mask]=positions
    # Normalized uniform-arclength RGB descriptor; reversal-invariant distances
    # used downstream, so this does not assert that bright means hot.
    signature=np.stack([np.interp(np.linspace(0,arc[-1],32),arc,curve[:,j]) for j in range(3)],1)/255
    return field,metadata,signature


def tail_direction(positions,mask,fraction):
    values=positions[mask];left=int((values<=fraction).sum());right=int((values>=1-fraction).sum())
    return (-1 if left<right else 1),dict(left=left,right=right,tie=left==right)


def restored_rank(rgb,field,metadata,direction):
    """Foreground arc ranks; failed geometric fit automatically uses luminance."""
    if field is None or not metadata['geometry_good']:return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),False
    mask=rgb.max(2)>10;values=field[mask]*direction
    _,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
    ranks=(np.cumsum(counts)-counts/2)/counts.sum();out=np.zeros(mask.shape,np.uint8)
    out[mask]=np.clip(np.rint(16+239*ranks[inverse]),16,255).astype(np.uint8)
    return out,True
