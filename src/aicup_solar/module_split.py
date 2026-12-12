"""Split the blacked-out foreground into modules.

Adjacent modules touch, so the black mask alone cannot separate them. A U-Net
predicts each module's *shrunken interior*; interiors never touch, so connected
components give one seed per module. Every foreground pixel is then assigned to
its nearest seed (interiors are shrunk by a constant, so the nearest-seed border
is the midline between neighbours) and a quadrilateral is fitted per region.
"""
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy import ndimage
from shapely.geometry import Polygon

SCALE = {"EO": 1, "IR": 2}  # working resolution multiplier
SHRINK = 3.0  # px at working resolution
COLORMAPS = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA, cv2.COLORMAP_MAGMA,
             cv2.COLORMAP_JET, cv2.COLORMAP_TURBO, cv2.COLORMAP_CIVIDIS]


def read_rgb(uri):
    path = uri.split(":", 1)[1] if uri.startswith("rgbfile:") else uri
    data = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if data is None:
        raise ValueError(f"Cannot read image {path}")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def working_image(rgb, modality, scale=None):
    s = SCALE[modality] if scale is None else scale
    return rgb if s == 1 else cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)


def parts(geometry):
    return [geometry] if geometry.geom_type == "Polygon" else [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon"]


def targets(polygons, shape, scale, shrink=SHRINK):
    """Return (interior, union) uint8 masks at working resolution."""
    interior = np.zeros(shape, np.uint8)
    union = np.zeros(shape, np.uint8)
    for polygon in polygons:
        for part in parts(polygon):
            points = np.asarray(part.exterior.coords[:-1]) * scale
            cv2.fillPoly(union, [np.rint(points).astype(np.int32)], 1)
            scaled = Polygon(points)
            for amount in (shrink, shrink / 2, shrink / 4):
                inner = scaled.buffer(-amount, join_style=2)
                if not inner.is_empty and inner.area >= 4:
                    break
            for piece in parts(inner):
                cv2.fillPoly(interior, [np.rint(np.asarray(piece.exterior.coords[:-1])).astype(np.int32)], 1)
    return interior, union


class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SplitNet(nn.Module):
    """ResNet-34 U-Net with a full-resolution stem for 1 px accurate borders."""

    def __init__(self, pretrained=True, outputs=2):
        super().__init__()
        from torchvision.models import resnet34, ResNet34_Weights
        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = Block(3, 32)
        self.e1 = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.e2 = nn.Sequential(r.maxpool, r.layer1)
        self.e3, self.e4, self.e5 = r.layer2, r.layer3, r.layer4
        self.d4 = Block(512 + 256, 256)
        self.d3 = Block(256 + 128, 128)
        self.d2 = Block(128 + 64, 64)
        self.d1 = Block(64 + 64, 64)
        self.d0 = Block(64 + 32, 32)
        self.head = nn.Conv2d(32, outputs, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        s = self.stem(x)
        a = self.e1(x); b = self.e2(a); c = self.e3(b); d = self.e4(c); e = self.e5(d)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d4(torch.cat([up(e, d), d], 1))
        y = self.d3(torch.cat([up(y, c), c], 1))
        y = self.d2(torch.cat([up(y, b), b], 1))
        y = self.d1(torch.cat([up(y, a), a], 1))
        y = self.d0(torch.cat([up(y, s), s], 1))
        return self.head(y)


@torch.no_grad()
def predict_interior(model, image, device="cuda", tta=True):
    """image: working-resolution RGB uint8. Returns float32 interior probability."""
    h, w = image.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    x = torch.from_numpy(np.pad(image, ((0, ph), (0, pw), (0, 0)))).to(device).permute(2, 0, 1)[None].float() / 255
    views = [(x, None)] + ([(x.flip(-1), (-1,)), (x.flip(-2), (-2,))] if tta else [])
    total = 0
    with torch.autocast("cuda", enabled=device == "cuda"):
        for view, dims in views:
            p = torch.sigmoid(model(view)[:, 0].float())
            total = total + (p if dims is None else p.flip(dims[0]))
    return (total / len(views))[0, :h, :w].cpu().numpy()


def ordered_quad(points):
    p = np.asarray(points, np.float64).reshape(4, 2)
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(1))), axis=0)


def fit_quad(contour):
    """Best 4-gon for a region contour (N,2): the hull simplification with the
    highest IoU against the hull, falling back to the min-area rectangle."""
    hull = cv2.convexHull(np.asarray(contour, np.float32))
    if len(hull) < 3:
        return None
    area = cv2.contourArea(hull)
    if area <= 0:
        return None
    best = cv2.boxPoints(cv2.minAreaRect(hull)); best_gap = abs(cv2.contourArea(best) - area)
    perimeter = cv2.arcLength(hull, True)
    for fraction in (.01, .02, .03, .05, .08, .12):
        approx = cv2.approxPolyDP(hull, perimeter * fraction, True)
        if len(approx) == 4:
            gap = abs(cv2.contourArea(approx) - area)
            if gap < best_gap:
                best, best_gap = approx.reshape(4, 2), gap
            break
    return ordered_quad(best)


def refine_quad(quad, contour, corner_fraction=.15):
    """Least-squares line per side from the contour points nearest that side
    (corner neighbourhoods excluded), then intersect adjacent lines. Unlike the
    convex hull this averages boundary noise instead of following its extremes."""
    quad = np.asarray(quad, np.float64); points = np.asarray(contour, np.float64)
    a = quad; b = np.roll(quad, -1, axis=0); d = b - a; length = np.linalg.norm(d, axis=1)
    if len(points) < 12 or length.min() < 4:
        return quad
    rel = points[:, None, :] - a[None]
    t = (rel * d[None]).sum(2) / (length ** 2)[None]
    distance = np.abs(rel[..., 0] * d[None, :, 1] - rel[..., 1] * d[None, :, 0]) / length[None]
    distance = np.where((t < 0) | (t > 1), 1e9, distance)
    side = distance.argmin(1)
    lines = []
    for k in range(4):
        chosen = (side == k) & (t[:, k] > corner_fraction) & (t[:, k] < 1 - corner_fraction) & (distance[:, k] < max(2., .2 * min(length[(k + 1) % 4], length[k - 1])))
        if chosen.sum() < 3:
            centre, normal = (a[k] + b[k]) / 2, np.array([d[k, 1], -d[k, 0]]) / length[k]
        else:
            q = points[chosen]; centre = q.mean(0)
            normal = np.linalg.svd(q - centre)[2][1]
        lines.append((normal, float(normal @ centre)))
    corners = []
    for k in range(4):
        (n1, c1), (n2, c2) = lines[k - 1], lines[k]
        m = np.array([n1, n2])
        if abs(np.linalg.det(m)) < 1e-6:
            return quad
        corners.append(np.linalg.solve(m, [c1, c2]))
    corners = np.array(corners)
    if np.abs(corners - quad).max() > max(4., .25 * length.min()) or not Polygon(corners).is_valid:
        return quad
    return corners


def offset_quad(quad, amount):
    """Move every edge outward by `amount` px (negative shrinks)."""
    if amount == 0:
        return quad
    grown = Polygon(quad).buffer(amount, join_style=2)
    if grown.is_empty or grown.geom_type != "Polygon":
        return quad
    points = np.asarray(grown.exterior.coords[:-1])
    return ordered_quad(points) if len(points) == 4 else quad


def split_modules(image, probability, modality, *, seed_threshold=.5, fg_threshold=10, max_distance=6.0,
                  min_seed=6, min_area=24, grow=0.5, mode="assign", refine=True, scale=None, shrink=SHRINK):
    """Return list of (quad in ORIGINAL pixel coords as (4,2) float, score)."""
    scale = SCALE[modality] if scale is None else scale
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(shrink) or shrink < 0:
        raise ValueError("scale must be positive and shrink nonnegative")
    foreground = image.max(2) > fg_threshold
    seeds, count = ndimage.label((probability > seed_threshold) & foreground)
    if count == 0:
        return []
    sizes = np.bincount(seeds.ravel(), minlength=count + 1)
    small = np.flatnonzero(sizes < min_seed)
    if len(small):
        seeds[np.isin(seeds, small)] = 0
    if mode == "assign":
        distance, index = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
        regions = seeds[index[0], index[1]]
        regions[(distance > max_distance) | ~foreground] = 0
    else:  # expand the seed itself
        regions = seeds
    output = []
    for label, box in enumerate(ndimage.find_objects(regions), start=1):
        if box is None:
            continue
        y, x = box
        mask = (regions[box] == label).astype(np.uint8)
        if mask.sum() < min_area:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        # pixel-centre contour -> pixel-edge coordinates of the region outline
        quad = fit_quad(contour)
        if quad is None:
            continue
        if refine:
            quad = ordered_quad(refine_quad(quad, contour))
        quad = offset_quad(quad + [x.start, y.start], grow + (.5 if mode == "assign" else shrink + .5))
        score = float(probability[box][seeds[box] == label].mean()) if (seeds[box] == label).any() else 0.
        output.append((quad / scale, score))
    return output
