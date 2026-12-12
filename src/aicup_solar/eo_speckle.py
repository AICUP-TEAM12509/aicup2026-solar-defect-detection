"""Training-free shattered-glass score for EO modules seen at close range.

Shattered glass covers a module with dense fine bright speckle. Busbars and cell gaps are
also thin and bright but form long straight lines, so they are removed by a line opening
before counting. The score is the share of module pixels carrying such speckle, minus the
median share among the image's other large modules (dust and glare affect them alike).
Modules too small for the speckle to be resolved get no score.
"""
import cv2
import numpy as np

from aicup_solar.module_cls import module_quad

SIZE = (384, 256)  # canonical raster (long, short)
EDGE = 12
MIN_SHORT_SIDE = 120  # px in the source image
SPECKLE = .08  # excess over local background as a share of the module's median level (+16)
MIN_REFERENCE = 3
# median speckle share of normal large modules in training; used when an image has too few
FALLBACK_CENTRE = 4.1

_SPOT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_H, _V = np.ones((1, 11), np.uint8), np.ones((11, 1), np.uint8)


def density(gray, polygon):
    """Percent of the module covered by non-linear fine bright speckle, or None if too small."""
    q = np.asarray(module_quad(polygon), np.float32)
    a = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    b = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    if a < b:
        q = np.roll(q, 1, axis=0); b = a
    if b < MIN_SHORT_SIDE:
        return None
    w, h = SIZE
    dest = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    crop = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(q, dest), (w, h), flags=cv2.INTER_AREA)[EDGE:-EDGE, EDGE:-EDGE]
    hat = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, _SPOT).astype(np.float32)
    lines = np.maximum(cv2.morphologyEx(hat, cv2.MORPH_OPEN, _H), cv2.morphologyEx(hat, cv2.MORPH_OPEN, _V))
    return float(((hat - lines) > SPECKLE * (float(np.median(crop)) + 16)).mean() * 100)


def module_scores(rgb, polygons):
    """Per module: speckle share above the image's typical share (NaN where not scorable)."""
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    values = np.array([np.nan if (d := density(gray, p)) is None else d for p in polygons], np.float32)
    known = values[np.isfinite(values)]
    centre = float(np.median(known)) if len(known) >= MIN_REFERENCE else FALLBACK_CENTRE
    return values - centre
