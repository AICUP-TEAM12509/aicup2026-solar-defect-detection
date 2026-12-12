import numpy as np
from shapely.geometry import box

from aicup_solar import ir_blob


def _scene(colour=False):
    rng = np.random.default_rng(0)
    image = np.zeros((300, 400), np.float32)
    polygons = []
    for r in range(3):
        for c in range(4):
            x, y = 10 + c * 95, 10 + r * 95
            ramp = np.linspace(90, 150, 90, dtype=np.float32)[None, :]  # tilt gradient inside every module
            image[y:y + 90, x:x + 90] = ramp + rng.normal(0, 1.5, (90, 90))
            image[y + 80:y + 84, x + 43:x + 47] += 25  # junction-box glow, same place in every module
            polygons.append(box(x, y, x + 90, y + 90))
    yy, xx = np.mgrid[:300, :400]
    image += 70 * np.exp(-((xx - 150) ** 2 + (yy - 140) ** 2) / (2 * 6 ** 2))  # one hot blob in module index 5
    gray = np.clip(image, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, 2), polygons


def test_blob_module_is_the_only_outlier():
    rgb, polygons = _scene()
    scores = ir_blob.module_scores(rgb, polygons)
    assert int(np.argmax(scores["z"])) == 5
    assert scores["z"][5] >= 8
    assert (np.delete(scores["z"], 5) < 4).all()  # gradient and repeated junction-box glow are not blobs


def test_empty_and_few_modules_use_fallback():
    rgb, polygons = _scene()
    assert ir_blob.module_scores(rgb, [])["z"].shape == (0,)
    few = ir_blob.module_scores(rgb, polygons[:3])
    assert np.isfinite(few["z"]).all() and (few["z"] < 8).all()
