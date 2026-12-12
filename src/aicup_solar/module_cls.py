"""Per-module crops and the anomaly / root-cause classifier."""
import cv2
import numpy as np
import torch
from torch import nn

from .module_split import fit_quad, COLORMAPS

CROP = (96, 160)  # height, width; modules are rotated so the long side is horizontal
MARGIN = .25  # context on each side, as a fraction of the module size


def classifier_view(rgb, modality):
    """Image as the classifiers see it.

    Thermal frames arrive either as grayscale or in a pseudo-colour palette whose
    luminance rises with temperature. Ranking the foreground luminance (histogram
    equalisation) approximately removes a monotonic tone curve, up to quantisation
    and foreground threshold changes. Nonmonotonic palettes such as JET/TURBO
    violate this assumption; this is not a universal palette inversion.
    Absolute temperature is not
    available in either encoding; a hotspot is defined relative to its surroundings.
    """
    if modality != "IR":
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    foreground = rgb.max(2) > 10
    out = np.zeros_like(gray)
    if foreground.any():
        values = gray[foreground]
        histogram = np.bincount(values, minlength=256).astype(np.float64)
        cdf = (np.cumsum(histogram) - histogram / 2) / histogram.sum()  # mid-rank, ties share a value
        out[foreground] = np.clip(np.rint(16 + 239 * cdf[values]), 16, 255).astype(np.uint8)
    return np.repeat(out[..., None], 3, 2)


def module_quad(polygon):
    """Corner-ordered quadrilateral (4,2) for any polygon."""
    points = np.asarray(polygon.exterior.coords[:-1] if polygon.geom_type == "Polygon" else polygon.convex_hull.exterior.coords[:-1], np.float32)
    return fit_quad(points)


def warp(image, quad, size=CROP, margin=MARGIN):
    """Perspective-rectify one module plus surrounding context."""
    q = np.asarray(quad, np.float32)
    if np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]) < np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, 1, axis=0)  # make edge 0-1 the long side
    h, w = size
    mx, my = w * margin / (1 + 2 * margin), h * margin / (1 + 2 * margin)
    dest = np.array([[mx, my], [w - 1 - mx, my], [w - 1 - mx, h - 1 - my], [mx, h - 1 - my]], np.float32)
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(q, dest), (w, h), flags=cv2.INTER_LINEAR)


def augment(crop, rng, palette):
    """crop uint8 HWC -> float32 CHW in [0,1]."""
    if rng.random() < .5:
        crop = crop[:, ::-1]
    if rng.random() < .5:
        crop = crop[::-1]
    crop = np.ascontiguousarray(crop)
    h, w = crop.shape[:2]
    if rng.random() < .8:  # imperfect localisation
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        dst = (src + rng.normal(0, .025, (4, 2)) * [w, h]).astype(np.float32)
        crop = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_LINEAR)
    black = crop.max(2, keepdims=True) <= 10
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    choice = rng.random()
    if choice < palette:  # thermal pseudo-colour: hotter must stay "hotter", so never invert
        crop = cv2.cvtColor(cv2.applyColorMap(gray, COLORMAPS[int(rng.integers(len(COLORMAPS)))]), cv2.COLOR_BGR2RGB)
    elif choice < palette + .15:
        crop = np.repeat(gray[..., None], 3, 2)
    value = crop.astype(np.float32) / 255
    if rng.random() < .7 and (crop[..., 0] != crop[..., 2]).any():  # colour images: white balance and saturation differ per site
        mean = value.mean(2, keepdims=True)
        value = (mean + (value - mean) * float(rng.uniform(.5, 1.4))) * rng.uniform(.85, 1.15, (1, 1, 3)).astype(np.float32)
        value = np.clip(value, 0, 1)  # a negative base would turn the gamma below into NaN
    value = np.clip(value ** float(rng.uniform(.7, 1.4)) * float(rng.uniform(.7, 1.3)) + float(rng.uniform(-.08, .08)), 0, 1)
    if rng.random() < .25:
        value = cv2.GaussianBlur(value, (3, 3), 0)
    value = value * ~black
    return np.ascontiguousarray(value.transpose(2, 0, 1))


class ModuleNet(nn.Module):
    def __init__(self, classes=1, pretrained=True, arch="resnet34"):
        super().__init__()
        import torchvision
        weights = "IMAGENET1K_V1" if pretrained else None
        self.body = getattr(torchvision.models, arch)(weights=weights)
        if hasattr(self.body, 'fc'):
            self.body.fc = nn.Linear(self.body.fc.in_features, classes)
        elif hasattr(self.body, 'classifier') and isinstance(self.body.classifier[-1], nn.Linear):
            self.body.classifier[-1] = nn.Linear(self.body.classifier[-1].in_features, classes)
        else:
            raise ValueError(f'Unsupported classifier head: {arch}')
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.body((x - self.mean) / self.std)
