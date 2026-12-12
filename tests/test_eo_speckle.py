import numpy as np
from shapely.geometry import box

from aicup_solar import eo_speckle


def _scene():
    rng = np.random.default_rng(0)
    image = np.full((420, 900), 60, np.uint8)
    polygons = []
    for c in range(4):
        x = 10 + c * 220
        image[10:410:40, x:x + 200] = 220  # busbars: long bright lines
        image[10:410, x:x + 200:50] = 220
        polygons.append(box(x, 10, x + 200, 410))
    ys, xs = rng.integers(20, 400, 3000), rng.integers(240, 420, 3000)  # shatter speckle on module 1
    image[ys, xs] = 200
    return np.repeat(image[..., None], 3, 2), polygons


def test_speckled_module_stands_out_and_lines_do_not():
    rgb, polygons = _scene()
    scores = eo_speckle.module_scores(rgb, polygons)
    assert int(np.argmax(scores)) == 1 and scores[1] >= 12
    assert (np.abs(np.delete(scores, 1)) < 2).all()


def test_small_modules_are_not_scored():
    rgb, _ = _scene()
    assert np.isnan(eo_speckle.module_scores(rgb, [box(0, 0, 60, 90)])).all()
