import numpy as np
from shapely.geometry import Polygon, box
from aicup_solar import module_split as ms
from aicup_solar.causes import cause, CAUSES


def grid(rows=3, cols=4, w=40, h=24, x0=20, y0=16):
    return [box(x0 + c * w, y0 + r * h, x0 + (c + 1) * w, y0 + (r + 1) * h) for r in range(rows) for c in range(cols)]


def test_interiors_of_touching_modules_do_not_touch():
    interior, union = ms.targets(grid(), (120, 200), 1)
    from scipy import ndimage
    assert ndimage.label(union)[1] == 1
    assert ndimage.label(interior)[1] == 12
    assert not (interior & ~union).any()


def test_split_recovers_touching_grid_from_ideal_interior():
    modules = grid()
    interior, union = ms.targets(modules, (120, 200), 1)
    image = np.repeat((union * 200).astype(np.uint8)[..., None], 3, 2)
    quads = ms.split_modules(image, interior.astype(np.float32), "EO", grow=0.)
    assert len(quads) == 12
    for quad, _ in quads:
        best = max(Polygon(quad).intersection(m).area / Polygon(quad).union(m).area for m in modules)
        assert best > .9


def test_scale_maps_back_to_original_pixels():
    modules = grid(w=20, h=12, x0=10, y0=8)
    interior, union = ms.targets(modules, (120, 200), 2)
    image = np.repeat((union * 200).astype(np.uint8)[..., None], 3, 2)
    quads = ms.split_modules(image, interior.astype(np.float32), "IR", grow=0.)
    assert len(quads) == 12
    assert max(q[:, 0].max() for q, _ in quads) < 95


def test_fit_quad_keeps_perspective_shape():
    quad = np.array([[0, 0], [100, 10], [90, 70], [5, 60]], float)
    dense = np.concatenate([np.linspace(quad[i], quad[(i + 1) % 4], 50) for i in range(4)])
    fitted = Polygon(ms.fit_quad(dense))
    assert fitted.intersection(Polygon(quad)).area / fitted.union(Polygon(quad)).area > .97


def test_cause_rules_cover_synthetic_sentences():
    assert cause("crack", "疑受外力衝擊而裂開") == "impact"
    assert cause("crack", "表層有小範圍破損") == "surface"
    assert cause("crack", "破裂已損及導電層，不僅是表面") == "conductive"
    assert cause("hotspot", "旁路二極體可能已導通") == "diode"
    assert cause("hotspot", "內部隱裂使電阻上升") == "internal"
    assert cause("hotspot", "模組板破裂使電阻上升") == "panel_break"
    assert set(CAUSES) == {"crack", "hotspot"}


def test_thermal_view_is_invariant_to_monotonic_palette():
    import cv2
    from aicup_solar import module_cls as mc
    rng = np.random.default_rng(0)
    gray = cv2.GaussianBlur(rng.integers(40, 250, (64, 80)).astype(np.uint8), (9, 9), 0)
    gray[:8] = 0  # blacked-out background
    plain = np.repeat(gray[..., None], 3, 2)
    curved = np.repeat((255 * (gray / 255.0) ** 2.2).astype(np.uint8)[..., None], 3, 2)
    curved[gray > 0] = np.maximum(curved[gray > 0], 11)
    a, b = mc.classifier_view(plain, "IR"), mc.classifier_view(curved, "IR")
    assert (a[:8] == 0).all() and (b[:8] == 0).all()
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 6
    assert mc.classifier_view(plain, "EO") is plain
