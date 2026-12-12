import numpy as np
import pytest
from aicup_solar.thermal_palette import palette_image, undo_palette


@pytest.mark.parametrize("palette", ["jet", "hot", "inferno", "turbo"])
def test_synthetic_full_lut_inverse_preserves_black(palette):
    gray = np.tile(np.arange(256, dtype=np.uint8), (32, 1))
    recovered, report = undo_palette(palette_image(gray, palette))
    assert report["palette"] == palette
    assert np.abs(recovered[..., 0].astype(float) - gray)[gray > 10].mean() < 2
    assert not recovered[:, 0].any()


def test_black_gray_and_unknown_palette_are_finite():
    for value in [0, 10, 200]:
        image = np.full((12, 16, 3), value, np.uint8)
        recovered, report = undo_palette(image)
        np.testing.assert_array_equal(recovered, image if value > 10 else np.zeros_like(image))
        assert report["palette"] == "gray"
    image = np.zeros((12, 16, 3), np.uint8); image[3:9, 4:12] = [0, 255, 0]
    recovered, report = undo_palette(image)
    assert report["palette"] == "unknown-luminance"
    assert np.isfinite(recovered).all() and not recovered[:3].any()
