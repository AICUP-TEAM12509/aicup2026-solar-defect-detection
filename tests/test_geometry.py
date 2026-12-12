import numpy as np
import pytest
from shapely.geometry import Polygon, box

from aicup_solar.geometry import (mask_to_polygons, polygons_to_mask, repair_polygon,
                                   simplify_polygon, clip_polygon, polygon_iou, iou_matrix)


def test_round_trip_holes_components_and_single_pixels():
    mask = np.zeros((14, 17), bool)
    mask[1:10, 1:10] = True
    mask[3:7, 3:7] = False
    mask[12, 15] = True
    polygons = mask_to_polygons(mask)
    assert len(polygons) == 2
    assert sum(len(p.interiors) for p in polygons) == 1
    assert sum(p.area for p in polygons) == mask.sum()
    np.testing.assert_array_equal(polygons_to_mask(polygons, mask.shape), mask)


def test_random_round_trips():
    rng = np.random.default_rng(2)
    for _ in range(20):
        mask = rng.random((12, 13)) > .5
        np.testing.assert_array_equal(polygons_to_mask(mask_to_polygons(mask), mask.shape), mask)


@pytest.mark.parametrize("points", [[], [(0, 0)], [(0, 0), (1, 1)],
                                    [(0, 0), (1, 1), (2, 2)]])
def test_degenerate(points):
    assert repair_polygon(points).is_empty


def test_repair_self_intersection_and_duplicates():
    bow = repair_polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
    assert bow.is_valid and bow.area == 2
    assert repair_polygon([(0, 0), (2, 0), (2, 0), (2, 2), (0, 2)]).area == 4
    with pytest.raises(ValueError):
        repair_polygon([(0, 0), (1, 0), (np.nan, 1)])


def test_clip_simplify_and_iou():
    clipped = clip_polygon(box(-2, -3, 6, 7), 4, 5)
    assert clipped.equals(box(0, 0, 4, 5))
    assert clip_polygon(box(20, 20, 30, 30), 4, 5).is_empty
    assert simplify_polygon(box(0, 0, 2, 2), .1).area == 4
    assert polygon_iou(clipped, clipped) == 1
    assert polygon_iou(clipped, box(10, 10, 11, 11)) == 0
    assert polygon_iou(Polygon(), Polygon()) == 0
    assert polygon_iou(box(0, 0, 2, 2), box(1, 0, 3, 2)) == pytest.approx(1 / 3)
    assert iou_matrix([], [clipped]).shape == (0, 1)
    assert iou_matrix([clipped], []).shape == (1, 0)
    np.testing.assert_array_equal(iou_matrix([clipped], [clipped]), [[1]])
    assert not polygons_to_mask([], (3, 4)).any()
    assert mask_to_polygons(np.zeros((0, 0))) == []
