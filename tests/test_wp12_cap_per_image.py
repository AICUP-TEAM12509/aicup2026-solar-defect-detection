import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("cap", Path(__file__).resolve().parents[1] / "scripts/wp12_cap_per_image.py")
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)


def test_keeps_single_and_empty():
    assert cap.cap_image([.9, .0], [9, 1], .1, 20) == [.9, .0]
    assert cap.cap_image([], [], .1, 20) == []


def test_keeps_strongest_z_drops_rest():
    assert cap.cap_image([.999, .999, .5], [9, 15, 2], .1, 20) == [0.0, .999, 0.0]


def test_second_kept_when_very_strong():
    assert cap.cap_image([.999, .999, .999], [25, 30, 10], .1, 20) == [.999, .999, 0.0]


def test_tie_on_z_uses_probability():
    assert cap.cap_image([.3, .8], [1, 1], .1, 20) == [0.0, .8]


def test_nan_z_never_passes_second_threshold():
    assert cap.cap_image([.9, .9], [10, float("nan")], .1, 20) == [.9, 0.0]


def test_length_mismatch():
    with pytest.raises(ValueError):
        cap.cap_image([.9], [1, 2], .1, 20)
