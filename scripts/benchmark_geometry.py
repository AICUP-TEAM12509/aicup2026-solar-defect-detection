"""Time the existing pixel-center rasterizer on synthetic 2000px geometry."""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aicup_solar.geometry import polygons_to_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("AICUP_DATA_ROOT", "D:/aicup-solar")))
    args = parser.parse_args()
    polygons = []
    rng = np.random.default_rng(0)
    for i in range(50):
        x = (i % 10)*210 + 40 + rng.uniform(-30, 30)
        y = (i // 10)*450 + 30 + rng.uniform(-30, 30)
        if i % 5 == 0:
            polygons.append(Polygon([(x-80, y-80), (x+80, y+80), (x-80, y+80), (x+80, y-80)]))
        else:
            polygons.append(Point(x, y).buffer(85, quad_segs=32).difference(Point(x, y).buffer(30, quad_segs=16)))
    times = []
    reference = None
    for _ in range(3):
        start = time.perf_counter()
        mask = polygons_to_mask(polygons, (2000, 2000))
        times.append(time.perf_counter()-start)
        assert mask.dtype == bool and 0 < mask.sum() < mask.size
        if reference is not None:
            np.testing.assert_array_equal(mask, reference)
        reference = mask
    report = dict(platform=platform.platform(), shapely=shapely.__version__, geos=shapely.geos_version_string,
                  image_shape=[2000, 2000], input_polygons=50, holes=40, self_intersections=10,
                  boundary_clipping=True, repetitions=3, seconds=times, max_seconds=max(times),
                  foreground_pixels=int(mask.sum()), method="existing row-wise union pixel-center intersects_xy")
    target = args.root / "runs" / f"wp2-geometry-{platform.system().lower()}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
