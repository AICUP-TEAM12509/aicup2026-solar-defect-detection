import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wp19_synthetic_crack as s  # noqa: E402


@pytest.mark.parametrize("paint", [s.paint_chips, s.paint_shatter, s.paint_lines, s.paint_crack])
def test_paint_changes_only_module_area(paint):
    crop = np.full((192, 320, 3), 120, np.uint8)
    out = paint(crop, np.random.default_rng(3))
    assert out.shape == crop.shape and out.dtype == np.uint8
    top, left, ih, iw = s.module_box(192, 320)
    changed = np.abs(out.astype(int) - crop).sum(2) > 0
    pad = 12  # blur may bleed a few pixels past the module edge
    outside = changed.copy(); outside[max(0, top - pad):top + ih + pad, max(0, left - pad):left + iw + pad] = False
    assert changed.any() and not outside.any()


def test_held_groups_are_the_unseen_types():
    assert s.HELD == ("G01", "G07")
