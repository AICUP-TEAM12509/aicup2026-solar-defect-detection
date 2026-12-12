import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wp16_external_ir as ext  # noqa: E402
from aicup_solar import module_cls as mc  # noqa: E402


def test_ext_crop_layout_matches_classifier_crop():
    gray = np.tile(np.arange(24, dtype=np.uint8) * 10, (40, 1))  # 40x24 portrait
    gray[5, 3] = 255  # a hot pixel
    crop = ext.ext_crop(gray)
    assert crop.shape == (*mc.CROP, 3) and crop.dtype == np.uint8
    assert (crop[..., 0] == crop[..., 1]).all() and (crop[..., 1] == crop[..., 2]).all()
    assert crop.min() >= 16 and crop.max() >= 240  # rank-equalised; resize softens the single hot pixel
    h, w = mc.CROP
    ih, iw = round(h / 1.5), round(w / 1.5)
    centre = crop[(h - ih) // 2:(h - ih) // 2 + ih, (w - iw) // 2:(w - iw) // 2 + iw, 0]
    assert centre.shape == (ih, iw)


def test_ext_crop_rotates_long_side_horizontal():
    gray = np.zeros((40, 24), np.uint8); gray[:20] = 200  # top half hot in portrait
    crop = ext.ext_crop(gray)[..., 0].astype(int)
    h, w = mc.CROP
    left, right = crop[h // 2, w // 2 - 20], crop[h // 2, w // 2 + 20]
    assert left != right  # the hot half lies along the horizontal axis after rotation


def test_class_mapping_disjoint():
    assert not ext.POSITIVE & ext.NEGATIVE
    assert "No-Anomaly" in ext.NEGATIVE and "Hot-Spot" in ext.POSITIVE
