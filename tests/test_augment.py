import numpy as np
import pytest

from aicup_solar.augment import copy_paste
from aicup_solar.geometry import polygons_to_mask


def scene():
    source = np.arange(36, dtype=np.float32).reshape(6, 6)
    mask = np.zeros((6, 6), bool)
    mask[1:5, 1:5] = True
    target = np.zeros((10, 10), np.float32)
    return source, mask, target


def test_same_transform_modalities_occlusion_and_inputs_unchanged():
    source, mask, target = scene()
    old = np.zeros((10, 10), bool)
    old[2:6, 3:7] = True  # completely hidden by new instance
    partial = np.zeros_like(old)
    partial[1:4, 2:5] = True
    result = copy_paste([source, source * 2], [target, target], mask, [old, partial],
                        position=(3, 2), seed=4)
    assert result.retained_indices == [1] and len(result.masks) == 2
    assert result.masks[-1].sum() == 16
    np.testing.assert_array_equal(result.images[1], result.images[0] * 2)
    np.testing.assert_array_equal(result.images[0][2:6, 3:7], source[1:5, 1:5])
    np.testing.assert_array_equal(result.masks[0], partial & ~result.masks[-1])
    for m, p in zip(result.masks, result.polygons):
        np.testing.assert_array_equal(polygons_to_mask(p, m.shape), m)
    assert target.sum() == 0 and old.sum() == 16 and mask.sum() == 16


def test_seed_clipping_and_feather():
    source, mask, target = scene()
    options = dict(position=(-1, 1), seed=42, angle_range=(-30, 30),
                   scale_range=(.8, 1.3), flip_probability=.5, feather=3)
    a = copy_paste([source, source], [target, target], mask, **options)
    b = copy_paste([source, source], [target, target], mask, **options)
    np.testing.assert_array_equal(a.images, b.images)
    np.testing.assert_array_equal(a.masks, b.masks)
    np.testing.assert_array_equal(a.images[0], a.images[1])
    assert not a.images[0][~a.masks[-1]].any()
    assert a.images[0].max() < source.max()
    out = copy_paste([source], [target], mask, position=(100, 100))
    assert out.masks == [] and not out.images[0].any()


def test_rgb_ir_dtypes_and_reject_misalignment():
    source, mask, target = scene()
    rgb = np.ones((6, 6, 3), np.uint8) * 250
    result = copy_paste([rgb, source], [np.zeros((10, 10, 3), np.uint8), target], mask,
                        position=(0, 0))
    assert result.images[0].dtype == np.uint8
    assert result.images[1].dtype == np.float32
    assert result.images[0][0, 0, 0] == 250
    with pytest.raises(ValueError):
        copy_paste([source[:3]], [target], mask, position=(0, 0))


def test_flip_rotation_holes_and_partial_border():
    source, mask, target = scene()
    flipped = copy_paste([source], [target], mask, position=(0, 0), flip_probability=1)
    np.testing.assert_array_equal(flipped.images[0][:4, :4], source[1:5, 1:5][:, ::-1])
    rotated = copy_paste([source], [target], mask, position=(0, 0), angle_range=(90, 90))
    np.testing.assert_array_equal(rotated.images[0][:4, :4], np.rot90(source[1:5, 1:5]))
    mask[2, 2] = False
    clipped = copy_paste([source], [target], mask, position=(-1, -1))
    assert clipped.masks[-1].sum() == 8
    assert not clipped.masks[-1][0, 0]  # hole survives translation/clipping
