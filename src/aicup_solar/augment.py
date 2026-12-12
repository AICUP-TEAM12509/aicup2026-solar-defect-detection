"""In-memory aligned copy-paste. No classes, file adapters or dataset schema."""
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import mask_to_polygons


@dataclass
class PasteResult:
    images: list[np.ndarray]
    masks: list[np.ndarray]
    polygons: list[list]
    retained_indices: list[int]
    transform: np.ndarray


def copy_paste(source_images, target_images, source_mask, target_masks=(), *,
               position, scale_range=(1.0, 1.0), angle_range=(0.0, 0.0),
               flip_probability=0.0, feather=0.0, seed=None):
    """Paste one source instance's tight crop at destination top-left (x,y).

    One seeded affine (scale, rotation, optional horizontal flip) serves every
    modality. Images use bilinear sampling; masks use nearest sampling. Returned
    masks are visible masks: remove pasted foreground from old instances and
    discard fully occluded ones; new instance is last. Feathering blends inward
    only, leaving pixels outside the hard new mask unchanged. Transform maps
    original source pixel-index coordinates into destination coordinates.
    """
    sources, targets = list(source_images), list(target_images)
    mask = np.asarray(source_mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("source_mask must be a nonempty 2D foreground mask")
    if not sources or len(sources) != len(targets):
        raise ValueError("Provide equal nonzero numbers of source and target modalities")
    shape = np.asarray(targets[0]).shape[:2]
    for s, t in zip(sources, targets):
        if (s.ndim not in (2, 3) or t.ndim != s.ndim or s.shape[:2] != mask.shape
                or t.shape[:2] != shape or s.shape[2:] != t.shape[2:]
                or s.dtype != t.dtype or s.dtype.kind not in "uif"):
            raise ValueError("Modalities must be aligned with matching numeric dtype/channels")
    old = [np.asarray(m, dtype=bool) for m in target_masks]
    if any(m.shape != shape for m in old):
        raise ValueError("target masks must match destination shape")
    for interval in (scale_range, angle_range):
        if len(interval) != 2 or not np.isfinite(interval).all() or interval[0] > interval[1]:
            raise ValueError("Invalid transform interval")
    if scale_range[0] <= 0 or not 0 <= flip_probability <= 1 or feather < 0 or not np.isfinite(feather):
        raise ValueError("Invalid scale, flip probability or feather")
    if len(position) != 2 or any(int(v) != v for v in position):
        raise ValueError("position must contain integer x,y")
    rng = np.random.default_rng(seed)
    scale = rng.uniform(*scale_range)
    angle = rng.uniform(*angle_range)
    flip = rng.random() < flip_probability
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    w, h = int(x1 - x0), int(y1 - y0)
    affine = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
    corners = np.array([[-.5, -.5, 1], [w-.5, -.5, 1],
                        [-.5, h-.5, 1], [w-.5, h-.5, 1]]) @ affine.T
    affine[:, 2] += np.asarray(position) - corners.min(axis=0) - .5
    translate = np.array([[(-1 if flip else 1), 0, (w-1 if flip else 0) - (-1 if flip else 1)*x0],
                          [0, 1, -y0], [0, 0, 1]], dtype=float)
    matrix = affine @ translate
    dh, dw = shape
    pasted = cv2.warpAffine(mask.astype(np.uint8), matrix, (dw, dh), flags=cv2.INTER_NEAREST) > 0
    # If the transformed instance falls entirely outside the destination, no-op.
    alpha = pasted.astype(np.float32)
    if feather and pasted.any():
        # Padding supplies a background even when the pasted region fills the image.
        distance = cv2.distanceTransform(np.pad(pasted.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        alpha *= np.minimum(distance / feather, 1)
    images = []
    for source, target in zip(sources, targets):
        warped = cv2.warpAffine(source.astype(np.float64), matrix, (dw, dh), flags=cv2.INTER_LINEAR)
        if target.ndim == 3 and warped.ndim == 2:
            warped = warped[..., None]
        a = alpha[..., None] if target.ndim == 3 else alpha
        blended = target.astype(float) * (1 - a) + warped * a
        if target.dtype.kind in "ui":
            limits = np.iinfo(target.dtype)
            blended = np.clip(np.rint(blended), limits.min, limits.max)
        images.append(blended.astype(target.dtype))
    masks, indices = [], []
    for i, m in enumerate(old):
        visible = m & ~pasted
        if visible.any():
            masks.append(visible)
            indices.append(i)
    if pasted.any():
        masks.append(pasted)
    return PasteResult(images, masks, [mask_to_polygons(m) for m in masks], indices, matrix)
