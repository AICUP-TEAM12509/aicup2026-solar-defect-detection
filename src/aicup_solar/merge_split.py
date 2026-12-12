"""Split predicted module quads that cover two adjacent modules (WP23).

The U-Net splitter sometimes leaves two touching modules as one quad. Such quads have about
twice the image's median module area. A quad in [lo, hi] x median is cut in half across the
axis whose halves best match the image's typical module aspect ratio, and only when the
halves fit that shape clearly better than the merged quad does.

Chosen on training out-of-fold predictions (solar_panel soft F1, lo 1.8 / hi 2.6, 6 neighbours, frames with >= 12 modules):
EO .9401 -> .9446, IR .9287 -> .9372 (global median only: .9457 / .9362, but it split
whole EO modules next to cut-off border modules on test frames). Deterministic, geometry only.
"""
import numpy as np
from shapely.geometry import Polygon

from .module_cls import module_quad

LO, HI = 1.8, 2.6


def aspect(q):
    a = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    b = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return max(a, b) / max(min(a, b), 1e-6)


def halves(q, axis):
    if axis == 0:
        m1, m2 = (q[0] + q[1]) / 2, (q[3] + q[2]) / 2
        return [np.array([q[0], m1, m2, q[3]]), np.array([m1, q[1], q[2], m2])]
    m1, m2 = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
    return [np.array([q[0], q[1], m2, m1]), np.array([m1, m2, q[2], q[3]])]


def split_merged(polygons, lo=LO, hi=HI, neighbours=6, use_global=True, min_modules=12):
    """Return (polygons, source_index) where source_index[k] is the input index of output k.

    neighbours > 0 compares each quad with the median area of its nearest neighbours instead of
    the whole image (cut-off modules at the image border drag the global median down)."""
    if len(polygons) < max(min_modules, 4):
        return list(polygons), list(range(len(polygons)))
    areas = np.array([p.area for p in polygons])
    med = float(np.median(areas))
    local = np.full(len(polygons), med)
    if neighbours:
        c = np.array([[p.centroid.x, p.centroid.y] for p in polygons])
        d = np.linalg.norm(c[:, None] - c[None], axis=2)
        np.fill_diagonal(d, np.inf)
        k = min(neighbours, len(polygons) - 1)
        local = np.median(areas[np.argsort(d, axis=1)[:, :k]], axis=1)
    quads = [np.asarray(module_quad(p), float) for p in polygons]
    typical = [aspect(q) for q, a in zip(quads, areas) if .7 * med < a < 1.4 * med]
    target = float(np.median(typical)) if typical else 1.7
    out, src = [], []
    for i, (p, q, a) in enumerate(zip(polygons, quads, areas)):
        if (not use_global or lo * med <= a <= hi * med) and lo * local[i] <= a <= hi * local[i]:
            options = [halves(q, 0), halves(q, 1)]
            err = [sum(abs(np.log(aspect(h) / target)) for h in o) for o in options]
            best = int(np.argmin(err))
            if err[best] < 2 * abs(np.log(aspect(q) / target)):
                out += [Polygon(h) for h in options[best]]
                src += [i, i]
                continue
        out.append(p)
        src.append(i)
    return out, src
