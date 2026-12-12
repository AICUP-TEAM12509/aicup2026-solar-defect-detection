"""Planar geometry only; no competition matching or scoring assumptions.

Coordinates are pixel *edges*: pixel (row, col) occupies
[col,col+1] x [row,row+1]. Rasterization samples pixel centers (boundary included).
Masks use foreground != 0, with 4-connected topology; holes remain interiors.
"""
import numpy as np
import shapely
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


def _polygon_parts(geometry):
    if isinstance(geometry, Polygon):
        return [geometry] if geometry.area > 0 else []
    if hasattr(geometry, "geoms"):
        return [part for child in geometry.geoms for part in _polygon_parts(child)]
    return []


def repair_polygon(value):
    """Return valid polygonal area, discarding line/point remnants of make_valid.

    Accept a shapely geometry or an Nx2 exterior ring; fewer than 3 distinct
    points and zero-area remnants become an empty Polygon. Nonfinite input fails.
    """
    if not isinstance(value, BaseGeometry):
        points = np.asarray(value, dtype=float)
        if points.size == 0:
            return Polygon()
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Expected finite Nx2 coordinates")
        if len(np.unique(points, axis=0)) < 3:
            return Polygon()
        value = Polygon(points)
    if not value.is_empty and not np.isfinite(shapely.get_coordinates(value)).all():
        raise ValueError("Coordinates must be finite")
    parts = _polygon_parts(shapely.make_valid(value))
    return unary_union(parts) if parts else Polygon()


def simplify_polygon(value, tolerance=0.0):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    return repair_polygon(repair_polygon(value).simplify(tolerance, preserve_topology=True))


def clip_polygon(value, width, height):
    if width < 0 or height < 0 or not np.isfinite([width, height]).all():
        raise ValueError("Image dimensions must be finite and nonnegative")
    return repair_polygon(repair_polygon(value).intersection(box(0, 0, width, height)))


def mask_to_polygons(mask):
    """Exact pixel-cell union, not contour approximation; preserves single pixels.

    Build horizontal runs to avoid constructing one polygon per foreground pixel.
    Return one Polygon per component, each retaining its interior rings.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    runs = []
    for y, row in enumerate(mask != 0):
        edges = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), (1, 1))))
        runs.extend(box(int(x0), y, int(x1), y + 1) for x0, x1 in edges.reshape(-1, 2))
    return _polygon_parts(unary_union(runs)) if runs else []


def polygons_to_mask(polygons, shape):
    """Rasterize union of polygonal geometries at pixel centers, row by row."""
    if len(shape) != 2 or any(int(v) != v or v < 0 for v in shape):
        raise ValueError("shape must be nonnegative (height, width)")
    h, w = map(int, shape)
    if isinstance(polygons, BaseGeometry):
        geometry = repair_polygon(polygons)
    else:
        geometry = unary_union([repair_polygon(p) for p in polygons])
    result = np.zeros((h, w), dtype=bool)
    if not geometry.is_empty:
        x = np.arange(w) + 0.5
        for y in range(h):
            result[y] = shapely.intersects_xy(geometry, x, y + 0.5)
    return result


def polygon_iou(first, second):
    """Area IoU; zero union (including two empty polygons) returns 0."""
    a, b = repair_polygon(first), repair_polygon(second)
    union = a.union(b).area
    return float(a.intersection(b).area / union) if union else 0.0


def iou_matrix(predictions, ground_truth):
    a = [repair_polygon(p) for p in predictions]
    b = [repair_polygon(p) for p in ground_truth]
    return np.array([[polygon_iou(p, g) for g in b] for p in a], dtype=float).reshape(len(a), len(b))
