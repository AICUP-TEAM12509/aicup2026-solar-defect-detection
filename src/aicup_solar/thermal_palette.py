"""Optional LUT experiments retained from the retired feature classifier.

Not used by the current pipeline. A nearest known LUT is not proof of palette
identity; unknown palettes, narrow colour ranges and JPEG damage are limitations.
Recovered indices are relative display values, never physical temperatures.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

PALETTES = {"jet": cv2.COLORMAP_JET, "hot": cv2.COLORMAP_HOT,
            "inferno": cv2.COLORMAP_INFERNO, "turbo": cv2.COLORMAP_TURBO}


def palette_image(gray, name):
    gray = np.asarray(gray, np.uint8)
    colored = cv2.cvtColor(cv2.applyColorMap(gray, PALETTES[name]), cv2.COLOR_BGR2RGB)
    colored[gray == 0] = 0
    return colored


def undo_palette(image):
    """Automatic nearest-LUT lookup; high residual falls back to luminance."""
    maximum, minimum = image.max(2), image.min(2)
    foreground = maximum > 10
    if not foreground.any() or ((maximum - minimum > 10) & foreground).sum() / foreground.sum() < .1:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray[~foreground] = 0
        return np.repeat(gray[..., None], 3, 2), dict(palette="gray", rmse=0.)
    pixels = image[foreground]
    subset = pixels[::max(1, len(pixels) // 2048)]
    candidates = []
    for name in PALETTES:
        lut = palette_image(np.arange(256, dtype=np.uint8).reshape(256, 1), name).reshape(256, 3)
        tree = cKDTree(lut.astype(float))
        distance, _ = tree.query(subset)
        candidates.append((float(np.sqrt(np.mean(distance ** 2))), name, tree))
    error, name, tree = min(candidates, key=lambda x: x[0])
    if error > 25:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        name = "unknown-luminance"
    else:
        _, indices = tree.query(image.reshape(-1, 3))
        gray = indices.reshape(image.shape[:2]).astype(np.uint8)
    gray[~foreground] = 0
    return np.repeat(gray[..., None], 3, 2), dict(palette=name, rmse=error)
