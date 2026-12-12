import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("wp32", Path(__file__).resolve().parents[1] / "scripts" / "wp32_grey_text_guard.py")
wp32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wp32)

SQ = [[0, 0], [1, 0], [1, 1], [0, 1]]
SQ2 = [[2, 0], [3, 0], [3, 1], [2, 1]]


def test_only_grey_hotspots_and_optional_cracks_are_copied():
    cand = {
        "test/IR/image/a.jpg": [{"label": "solar_panel", "points": SQ}, {"label": "solar_panel", "points": SQ2}],
        "test/IR/image/b.jpg": [{"label": "solar_panel", "points": SQ}],
        "test/EO/image/c.jpg": [{"label": "solar_panel", "points": SQ}],
    }
    ref = {
        "test/IR/image/a.jpg": [{"label": "hotspot", "points": SQ, "reason": "r1"}, {"label": "solar_panel", "points": SQ2}],
        "test/IR/image/b.jpg": [{"label": "hotspot", "points": SQ, "reason": "r2"}],
        "test/EO/image/c.jpg": [{"label": "crack", "points": SQ, "reason": "r3"}],
    }
    donor = {"test/IR/image/a.jpg": [{"label": "hotspot", "points": SQ, "reason": "donor"}]}
    grey = {"test/IR/image/a.jpg": True, "test/IR/image/b.jpg": False}
    out, stats = wp32.guard(cand, ref, donor, grey)
    assert out["test/IR/image/a.jpg"][0] == {"label": "hotspot", "points": SQ, "reason": "donor"}
    assert out["test/IR/image/a.jpg"][1]["label"] == "solar_panel"
    assert out["test/IR/image/b.jpg"][0]["label"] == "solar_panel"  # colour frame untouched
    assert out["test/EO/image/c.jpg"][0]["label"] == "solar_panel"
    assert cand["test/IR/image/a.jpg"][0]["label"] == "solar_panel"  # input not mutated
    out, stats = wp32.guard(cand, ref, donor, grey, copy_crack=True)
    assert out["test/EO/image/c.jpg"][0] == {"label": "crack", "points": SQ, "reason": "r3"}
    assert stats["relabelled_crack"] == 1 and stats["relabelled_hotspot"] == 1


def test_missing_geometry_is_counted_not_added():
    cand = {"test/IR/image/a.jpg": [{"label": "solar_panel", "points": SQ2}]}
    ref = {"test/IR/image/a.jpg": [{"label": "hotspot", "points": SQ, "reason": "r"}]}
    out, stats = wp32.guard(cand, ref, {}, {"test/IR/image/a.jpg": True})
    assert out == cand and stats["missing_geometry"] == 1
