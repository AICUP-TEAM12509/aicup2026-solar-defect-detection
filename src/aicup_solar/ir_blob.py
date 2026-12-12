"""Training-free hot-blob score for IR modules.

A hotspot shows up as a compact region clearly hotter than the rest of its own module.
The score is a white top-hat (local excess over the module's own smooth background),
normalised by the image-wide noise of that same residual, after removing structure that
repeats at the same place in most modules of the image (junction boxes, frame glow).
No labels and no learned weights are involved, so the score does not depend on the scene
or on the colour palette as long as luminance is monotonic in temperature.
"""
import cv2
import numpy as np

from aicup_solar.module_cls import module_quad

GRID = (48, 32)  # canonical module raster (long side, short side)
BORDER = 2  # canonical cells ignored at every edge (frame, neighbour bleed)
REPEAT_QUANTILE = 70  # structure present in this share of the symmetrised stack is "normal"
MIN_REPEAT_MODULES = 6
BACKGROUND_KERNEL = 17  # canonical cells; larger than any blob we want to keep
# For images with too few modules: upper quartiles of the per-image centre and scale over the
# 908 training images that have enough modules (conservative: fewer detections).
FALLBACK_CENTRE, FALLBACK_SCALE = 16.2, 6.5
NOISE_FLOOR = 3.0  # grey levels; JPEG and sensor noise


def thermal_intensity(rgb):
    """Float image that rises with temperature: luminance, for grey and pseudo-colour frames.

    Recolouring grey training frames with INFERNO / MAGMA / HOT (JPEG re-encoded) keeps the
    detector working at the same threshold (F1 at z>=8: .74 / .73 / .64, grey .66), so no
    palette-specific handling is applied. A channel-mean variant scored higher when forced
    on those palettes, but its automatic trigger never fired on the recoloured training
    frames, so it could not be validated and is not used."""
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)


def _canonical(image, quad):
    q = np.asarray(quad, np.float32)
    if np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]) < np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, 1, axis=0)
    long_side = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    short_side = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    w, h = GRID
    dest = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    flag = cv2.INTER_AREA if long_side > w else cv2.INTER_LINEAR
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(q, dest), (w, h), flags=flag), long_side, short_side


def module_scores(rgb, polygons):
    """Return per-module dict arrays: z (noise-normalised peak excess), area (share of the
    module above half the peak excess), excess (raw grey levels), small (module too small)."""
    lum = thermal_intensity(rgb)
    n = len(polygons)
    out = dict(z=np.zeros(n, np.float32), area=np.zeros(n, np.float32), excess=np.zeros(n, np.float32), small=np.zeros(n, bool))
    if not n:
        return out
    w, h = GRID
    hats = np.zeros((n, h, w), np.float32)
    for i, polygon in enumerate(polygons):
        crop, long_side, short_side = _canonical(lum, module_quad(polygon))
        out["small"][i] = short_side < 10
        crop8 = np.clip(crop, 0, 255).astype(np.uint8)
        # the module's own smooth background (tilt gradients, warm halves) without compact blobs
        background = cv2.medianBlur(cv2.copyMakeBorder(crop8, 8, 8, 8, 8, cv2.BORDER_REFLECT), BACKGROUND_KERNEL)[8:-8, 8:-8]
        hats[i] = cv2.GaussianBlur(crop - background.astype(np.float32), (3, 3), 0)
    inner = np.zeros((h, w), bool)
    inner[BORDER:h - BORDER, BORDER:w - BORDER] = True
    if n >= MIN_REPEAT_MODULES:
        stack = np.concatenate([hats, hats[:, ::-1, ::-1]])
        hats = np.clip(hats - np.percentile(stack, REPEAT_QUANTILE, axis=0), 0, None)
    peaks = np.where(inner, hats, 0).reshape(n, -1).max(1)
    if n >= MIN_REPEAT_MODULES:
        centre = float(np.median(peaks))
        scale = 1.4826 * float(np.median(np.abs(peaks - centre)))
    else:  # too few modules to estimate what is typical in this image
        centre, scale = FALLBACK_CENTRE, FALLBACK_SCALE
    scale = max(scale, NOISE_FLOOR)
    for i in range(n):
        v = np.where(inner, hats[i], 0)
        peak = float(peaks[i])
        out["excess"][i] = peak
        out["z"][i] = (peak - centre) / scale
        out["area"][i] = float((v > peak / 2).sum()) / inner.sum() if peak > 0 else 0.0
    return out
